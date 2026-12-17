//! Transitional Rust HTTP edge. Owns static delivery and streaming HTTP, while the
//! Python manager still owns simulation lifecycle, authorization and encoder state.
//! Never connect to a user-controlled upstream or expose the manager outside loopback.
use axum::{Router, serve::ListenerExt, body::Body, extract::{Request, State}, http::{HeaderMap, HeaderValue, Method, StatusCode, Uri, Version, header}, response::{IntoResponse, Response}};
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use std::{net::Ipv4Addr, path::PathBuf, sync::Arc, time::Duration};
use tokio::{net::{TcpListener, TcpStream}, time::timeout};

#[derive(Clone)]
struct Edge {
    port: u16,
    upstream: u16,
    web: Arc<PathBuf>,
}

fn failure(status: StatusCode, detail: &'static str) -> Response {
    (status, [(header::CACHE_CONTROL, "no-store"), (header::X_CONTENT_TYPE_OPTIONS, "nosniff")], detail).into_response()
}

fn local_host(host: &str, port: u16) -> bool {
    host == format!("127.0.0.1:{port}") || host == format!("localhost:{port}") || (port == 80 && matches!(host, "127.0.0.1" | "localhost"))
}

fn strip_hop_headers(headers: &mut HeaderMap) {
    let extra: Vec<_> = headers.get_all(header::CONNECTION).iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .filter_map(|v| header::HeaderName::from_bytes(v.trim().as_bytes()).ok()).collect();
    for name in extra { headers.remove(name); }
    for name in ["connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "proxy-connection", "te", "trailer", "transfer-encoding", "upgrade"] {
        headers.remove(name);
    }
}

// Explicit allowlist matches the manager's assets; never serve the repository tree.
fn asset(path: &str) -> Option<(&'static str, &'static str)> {
    match path {
        "/" | "/index.html" => Some(("index.html", "text/html; charset=utf-8")),
        "/style.css" => Some(("style.css", "text/css; charset=utf-8")),
        "/app.js" => Some(("app.js", "text/javascript; charset=utf-8")),
        "/videos.js" => Some(("videos.js", "text/javascript; charset=utf-8")),
        "/field-view.js" => Some(("field-view.js", "text/javascript; charset=utf-8")),
        "/discovery.js" => Some(("discovery.js", "text/javascript; charset=utf-8")),
        "/analysis-wire.js" => Some(("analysis-wire.js", "text/javascript; charset=utf-8")),
        "/environments.js" => Some(("environments.js", "text/javascript; charset=utf-8")),
        "/optics.js" => Some(("optics.js", "text/javascript; charset=utf-8")),
        "/morphology.js" => Some(("morphology.js", "text/javascript; charset=utf-8")),
        "/native-protocol.js" => Some(("native-protocol.js", "text/javascript; charset=utf-8")),
        "/native-runtime.js" => Some(("native-runtime.js", "text/javascript; charset=utf-8")),
        "/native-presenter.js" => Some(("native-presenter.js", "text/javascript; charset=utf-8")),
        "/native-decode-worker.js" => Some(("native-decode-worker.js", "text/javascript; charset=utf-8")),
        _ => None,
    }
}

async fn forward(edge: &Edge, mut req: Request) -> Response {
    // Python's bounded request parser requires a fixed content length, not chunked upload.
    if req.method() == Method::POST && (req.headers().contains_key(header::TRANSFER_ENCODING)
        || req.headers().get(header::CONTENT_LENGTH).and_then(|h| h.to_str().ok()).and_then(|v| v.parse::<u64>().ok()).is_none()) {
        return failure(StatusCode::LENGTH_REQUIRED, "Fixed Content-Length required");
    }
    if req.headers().get_all(header::CONNECTION).iter().filter_map(|v| v.to_str().ok()).flat_map(|v| v.split(',')).any(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "content-length" | "content-type" | "host" | "origin" | "x-flutter-token")) {
        return failure(StatusCode::BAD_REQUEST, "Invalid connection headers");
    }
    let uri = req.uri().path_and_query().map(|u| u.as_str()).unwrap_or("/");
    let uri: Uri = match uri.parse() { Ok(v) => v, Err(_) => return failure(StatusCode::BAD_REQUEST, "Invalid URI") };
    let authority = format!("127.0.0.1:{}", edge.upstream);
    let origin = req.headers().contains_key(header::ORIGIN);
    strip_hop_headers(req.headers_mut());
    req.headers_mut().insert(header::HOST, HeaderValue::from_str(&authority).expect("loopback host"));
    if origin { req.headers_mut().insert(header::ORIGIN, HeaderValue::from_str(&format!("http://{authority}")).expect("loopback origin")); }
    // The upstream is HTTP/1.0, so no pool or per-frame allocation of a complete response.
    *req.uri_mut() = uri;
    *req.version_mut() = Version::HTTP_11;
    let socket = match timeout(Duration::from_secs(3), TcpStream::connect((Ipv4Addr::LOCALHOST, edge.upstream))).await {
        Ok(Ok(s)) => s, _ => return failure(StatusCode::BAD_GATEWAY, "Manager unavailable"),
    };
    let _ = socket.set_nodelay(true);
    let (mut tx, conn) = match http1::handshake::<_, Body>(TokioIo::new(socket)).await {
        Ok(v) => v, Err(_) => return failure(StatusCode::BAD_GATEWAY, "Manager connection failed"),
    };
    tokio::spawn(async move { let _ = conn.await; });
    // Bound headers wait, not the live body. Once headers arrive, Hyper relays body
    // chunks directly with HTTP flow control. No accumulating uncompressed frame queue.
    let mut response = match timeout(Duration::from_secs(180), tx.send_request(req)).await {
        Ok(Ok(v)) => v, Ok(Err(_)) => return failure(StatusCode::BAD_GATEWAY, "Manager response failed"),
        Err(_) => return failure(StatusCode::GATEWAY_TIMEOUT, "Manager response timeout"),
    };
    strip_hop_headers(response.headers_mut());
    *response.version_mut() = Version::HTTP_11;
    response.map(Body::new)
}

async fn handle(State(edge): State<Edge>, req: Request) -> Response {
    // Preserve the manager's DNS-rebinding and cross-origin protections before
    // rewriting Host/Origin to the private upstream port. Reject absolute-form targets.
    let host = req.headers().get(header::HOST).and_then(|v| v.to_str().ok()).unwrap_or("");
    if !local_host(host, edge.port) || req.uri().scheme().is_some() || req.uri().authority().is_some() {
        return failure(StatusCode::FORBIDDEN, "Invalid host");
    }
    if req.headers().get_all(header::ORIGIN).iter().any(|v| !v.to_str().ok().and_then(|s| s.strip_prefix("http://")).is_some_and(|h| local_host(h, edge.port))) {
        return failure(StatusCode::FORBIDDEN, "Invalid origin");
    }
    if req.method() != Method::GET && req.method() != Method::POST {
        return failure(StatusCode::METHOD_NOT_ALLOWED, "Unsupported method");
    }
    let path = req.uri().path();
    if req.method() == Method::GET {
        if path == "/_flutter_edge_health" { return (StatusCode::OK, "flutter-observatory").into_response(); }
        if let Some((file, kind)) = asset(path) {
            return match tokio::fs::read(edge.web.join(file)).await {
                Ok(data) => ([(header::CONTENT_TYPE, kind), (header::CACHE_CONTROL, "no-store"), (header::X_CONTENT_TYPE_OPTIONS, "nosniff"), (header::HeaderName::from_static("cross-origin-resource-policy"), "same-origin")], data).into_response(),
                Err(_) => failure(StatusCode::NOT_FOUND, "Asset unavailable"),
            };
        }
    }
    if !path.starts_with("/api/") { return failure(StatusCode::NOT_FOUND, "Not found"); }
    forward(&edge, req).await
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let upstream: u16 = args.next().ok_or("missing upstream port")?.to_str().ok_or("invalid upstream port")?.parse()?;
    let port: u16 = args.next().ok_or("missing public port")?.to_str().ok_or("invalid public port")?.parse()?;
    let web = PathBuf::from(args.next().ok_or("missing web root")?);
    if upstream == 0 || args.next().is_some() || !web.join("index.html").is_file() { return Err("invalid server configuration".into()); }
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port)).await.map_err(|e| {
        std::io::Error::new(e.kind(), format!("Cannot bind public port {port}: {e}. Stop the previous instance or request another port (0 = automatic)."))
    })?;
    let port = listener.local_addr()?.port();
    let app = Router::new().fallback(handle).with_state(Edge { port, upstream, web: Arc::new(web) });
    println!("FLUTTER_HTTP_PORT={port}");
    use std::io::Write;
    std::io::stdout().flush()?;
    axum::serve(listener.tap_io(|socket| { let _ = socket.set_nodelay(true); }), app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn loopback_policy() {
        for h in ["127.0.0.1:8000", "localhost:8000"] { assert!(local_host(h, 8000)); }
        for h in ["evil.test:8000", "localhost:8001", "localhost:8000@evil.test", "127.0.0.1"] { assert!(!local_host(h, 8000)); }
        assert!(asset("/native-decode-worker.js").is_some());
        assert!(asset("/src/engine.rs").is_none());
        assert!(asset("/../Cargo.toml").is_none());
    }
    #[test]
    fn connection_headers_are_not_forwarded() {
        let mut h=HeaderMap::new();
        h.insert(header::CONNECTION, HeaderValue::from_static("keep-alive, x-hop"));
        h.insert("x-hop", HeaderValue::from_static("remove"));
        h.insert("x-flutter-token", HeaderValue::from_static("preserve"));
        strip_hop_headers(&mut h);
        assert!(!h.contains_key(header::CONNECTION));
        assert!(!h.contains_key("x-hop"));
        assert!(h.contains_key("x-flutter-token"));
    }
}

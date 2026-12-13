import { Pointers } from "./gesture";
import { clamp, h, setText } from "./util";

interface Shot {
  src: string;
  /** Alt text, also shown as the caption. */
  alt: string;
  ratio: number;
}

const image = h("img", { draggable: false });
const caption = h("p", { class: "viewer-caption" });
const close = h("button", { type: "button", class: "icon-button viewer-close", "aria-label": "Close viewer" }, "×");
const previous = h("button", { type: "button", class: "viewer-step", "aria-label": "Previous picture" }, "‹");
const next = h("button", { type: "button", class: "viewer-step", "aria-label": "Next picture" }, "›");
const dialog = h(
  "dialog",
  { class: "viewer", "aria-label": "Picture viewer" },
  previous,
  h("figure", {}, image, h("figcaption", {}, caption)),
  next,
  close,
);

let shots: Shot[] = [];
let index = 0;

const MAX_ZOOM = 16;
/** Zoom factor and offset of the picture from its resting place, in screen pixels. */
let zoom = 1;
let pan = { x: 0, y: 0 };
const pointers = new Pointers();
/** Pointer travel since the first finger went down. */
let travel = 0;
/** A press that panned or pinched does not also close the viewer when it ends. */
let swallowClick = false;

/** Opens `link`'s picture in the centre of the page, with its siblings inside `scope` to step through. */
export function openViewer(link: HTMLAnchorElement, scope: ParentNode): void {
  const links = [...scope.querySelectorAll<HTMLAnchorElement>("a.shot-link")];
  // Copied, because an archive refresh may replace the links while the viewer is open.
  shots = links.map(describe);
  index = Math.max(0, links.indexOf(link));
  if (!dialog.isConnected) document.body.append(dialog);
  previous.hidden = next.hidden = shots.length < 2;
  paint();
  if (!dialog.open) dialog.showModal();
  window.addEventListener("keydown", onKey, true);
}

function describe(link: HTMLAnchorElement): Shot {
  const img = link.querySelector("img");
  return {
    src: link.href,
    alt: img?.alt ?? "",
    ratio: img?.naturalHeight ? img.naturalWidth / img.naturalHeight : 1,
  };
}

function paint(): void {
  const shot = shots[index];
  if (!shot) return;
  image.src = shot.src;
  image.alt = shot.alt;
  image.style.setProperty("--ratio", String(shot.ratio));
  resetZoom();
  setText(caption, shots.length > 1 ? `${shot.alt} · ${index + 1} of ${shots.length}` : shot.alt);
  previous.disabled = index === 0;
  next.disabled = index === shots.length - 1;
}

function step(by: number): void {
  index = clamp(index + by, 0, shots.length - 1);
  paint();
}

function resetZoom(): void {
  zoom = 1;
  pan = { x: 0, y: 0 };
  applyZoom();
}

/** Zooms by `factor`, keeping the picture point under (`clientX`, `clientY`) in place. */
function zoomAt(factor: number, clientX: number, clientY: number): void {
  const next = clamp(zoom * factor, 1, MAX_ZOOM);
  if (next === zoom) return;
  const rect = image.getBoundingClientRect();
  // The transform scales about the centre, so measure from the untransformed centre.
  const cx = rect.left + rect.width / 2 - pan.x;
  const cy = rect.top + rect.height / 2 - pan.y;
  const k = next / zoom;
  pan = { x: (clientX - cx) - (clientX - cx - pan.x) * k, y: (clientY - cy) - (clientY - cy - pan.y) * k };
  zoom = next;
  applyZoom();
}

/** The picture may move only until its edge reaches the edge of its resting place. */
function applyZoom(): void {
  const limitX = ((zoom - 1) * image.offsetWidth) / 2;
  const limitY = ((zoom - 1) * image.offsetHeight) / 2;
  pan = { x: clamp(pan.x, -limitX, limitX), y: clamp(pan.y, -limitY, limitY) };
  image.style.transform = zoom === 1 ? "" : `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`;
  image.classList.toggle("is-zoomed", zoom > 1);
}

/** Runs before the page's own shortcuts and keeps every key from them; Escape still closes the dialog. */
function onKey(e: KeyboardEvent): void {
  // The close event arrives a little after the dialog is gone.
  if (!dialog.open) return;
  e.stopPropagation();
  if (e.key === "ArrowLeft") step(-1);
  else if (e.key === "ArrowRight") step(1);
  else if (e.key === "0") resetZoom();
  else if (e.key === "+" || e.key === "=" || e.key === "-") {
    const rect = image.getBoundingClientRect();
    zoomAt(e.key === "-" ? 1 / 1.5 : 1.5, rect.left + rect.width / 2, rect.top + rect.height / 2);
  }
}

image.addEventListener("load", () => {
  if (image.naturalHeight) image.style.setProperty("--ratio", String(image.naturalWidth / image.naturalHeight));
});
// Anywhere over the viewer zooms, about the pointer.
dialog.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    const lines = e.deltaMode === WheelEvent.DOM_DELTA_LINE ? 16 : e.deltaMode === WheelEvent.DOM_DELTA_PAGE ? 400 : 1;
    zoomAt(Math.exp(clamp(-e.deltaY * lines, -300, 300) * 0.002), e.clientX, e.clientY);
  },
  { passive: false },
);
// One finger (or the mouse) pans a zoomed picture; two fingers pan and pinch, anywhere in the viewer.
dialog.addEventListener("pointerdown", (e) => {
  if (e.button !== 0 || (e.target as Element).closest("button, figcaption")) return;
  e.preventDefault();
  if (pointers.count === 0) {
    travel = 0;
    swallowClick = false;
  }
  pointers.down(e);
  if (zoom > 1) image.classList.add("is-dragging");
});
dialog.addEventListener("pointermove", (e) => {
  const step = pointers.move(e);
  if (!step) return;
  travel += Math.hypot(step.dx, step.dy);
  pan = { x: pan.x + step.dx, y: pan.y + step.dy };
  applyZoom();
  if (step.scale !== 1) zoomAt(step.scale, step.x, step.y);
});
const endDrag = (e: PointerEvent) => {
  const multi = pointers.multi;
  if (!pointers.up(e) || pointers.count > 0) return;
  if (multi || travel > 4) swallowClick = true;
  image.classList.remove("is-dragging");
};
dialog.addEventListener("pointerup", endDrag);
dialog.addEventListener("pointercancel", endDrag);
// Double-click zooms in on that spot, or back out.
image.addEventListener("dblclick", (e) => {
  if (zoom > 1) resetZoom();
  else zoomAt(3, e.clientX, e.clientY);
});
previous.addEventListener("click", () => step(-1));
next.addEventListener("click", () => step(1));
// Anywhere outside the picture and the buttons closes.
dialog.addEventListener("click", (e) => {
  if (swallowClick) {
    swallowClick = false;
    return;
  }
  const target = e.target as Element;
  if (target === close || !target.closest("img, button, figcaption")) dialog.close();
});
dialog.addEventListener("close", () => {
  window.removeEventListener("keydown", onKey, true);
  pointers.clear();
  image.classList.remove("is-dragging");
  resetZoom();
});

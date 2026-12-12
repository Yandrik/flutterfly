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
  setText(caption, shots.length > 1 ? `${shot.alt} · ${index + 1} of ${shots.length}` : shot.alt);
  previous.disabled = index === 0;
  next.disabled = index === shots.length - 1;
}

function step(by: number): void {
  index = clamp(index + by, 0, shots.length - 1);
  paint();
}

/** Runs before the page's own shortcuts and keeps every key from them; Escape still closes the dialog. */
function onKey(e: KeyboardEvent): void {
  // The close event arrives a little after the dialog is gone.
  if (!dialog.open) return;
  e.stopPropagation();
  if (e.key === "ArrowLeft") step(-1);
  else if (e.key === "ArrowRight") step(1);
}

image.addEventListener("load", () => {
  if (image.naturalHeight) image.style.setProperty("--ratio", String(image.naturalWidth / image.naturalHeight));
});
previous.addEventListener("click", () => step(-1));
next.addEventListener("click", () => step(1));
// Anywhere outside the picture and the buttons closes.
dialog.addEventListener("click", (e) => {
  const target = e.target as Element;
  if (target === close || !target.closest("img, button, figcaption")) dialog.close();
});
dialog.addEventListener("close", () => window.removeEventListener("keydown", onKey, true));

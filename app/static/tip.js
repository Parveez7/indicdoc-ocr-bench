/** One shared tooltip, shown on hover and on keyboard focus. */
export function attachTip(element, text) {
  const tip = document.getElementById("tip");
  const move = (event) => {
    tip.textContent = text;
    tip.hidden = false;
    const box = event.type === "focus" ? element.getBoundingClientRect() : { right: event.clientX, bottom: event.clientY };
    tip.style.left = `${Math.max(8, Math.min(box.right + 12, innerWidth - tip.offsetWidth - 8))}px`;
    tip.style.top = `${Math.min(box.bottom + 12, innerHeight - tip.offsetHeight - 8)}px`;
  };
  element.addEventListener("pointermove", move);
  element.addEventListener("focus", move);
  for (const type of ["pointerleave", "blur"]) element.addEventListener(type, () => { tip.hidden = true; });
}

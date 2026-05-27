window.White = (() => {
  const select = (selector, root = document) => root.querySelector(selector);
  const all = (selector, root = document) => [...root.querySelectorAll(selector)];
  const text = (selector, value) => {
    const element = select(selector);
    if (element) element.textContent = value;
  };
  const ready = (callback) => {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", callback);
    } else {
      callback();
    }
  };

  return { select, all, text, ready };
})();

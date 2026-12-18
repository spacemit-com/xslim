"use strict";

const directories = { codex: ".agents", dsh: ".dsh", claude: ".claude" };
const chinese = document.documentElement.lang === "zh-CN";

for (const section of document.querySelectorAll("[data-switch]")) {
  const choices = section.querySelectorAll("[data-value]");
  for (const button of choices) {
    button.addEventListener("click", () => {
      const value = button.dataset.value;
      for (const item of choices) item.setAttribute("aria-pressed", item === button);
      for (const option of section.querySelectorAll("[data-option]")) {
        option.hidden = option.dataset.option !== value;
      }
      if (section.dataset.switch === "host") {
        document.getElementById("host").textContent = value;
        document.getElementById("path").textContent = directories[value] + "/skills/xslim-tune/SKILL.md";
      }
      if (section.dataset.switch === "mode") {
        const bit = section.querySelector(".bit");
        bit.textContent = { static: "INT8", dynamic: "Dyn INT8", none: "FP16" }[value];
        bit.classList.toggle("float", value === "none");
      }
    });
  }
}

for (const button of document.querySelectorAll(".copy")) {
  const label = button.querySelector("span");
  const original = label.textContent;
  let timer;
  button.addEventListener("click", async () => {
    const source = button.closest(".panel").querySelector("[data-copy]:not([hidden])");
    try {
      await navigator.clipboard.writeText(source.textContent);
      label.textContent = chinese ? "已复制" : "Copied";
    } catch {
      // Local files and some browsers restrict clipboard access.
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(source);
      selection.removeAllRanges();
      selection.addRange(range);
      label.textContent = chinese ? "请手动复制" : "Copy selection";
    }
    clearTimeout(timer);
    timer = setTimeout(() => { label.textContent = original; }, 2200);
  });
}

const language = document.querySelector(".language");
function keepSection() {
  language.hash = location.hash;
}
keepSection();
window.addEventListener("hashchange", keepSection);

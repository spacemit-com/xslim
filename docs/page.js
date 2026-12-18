"use strict";

const directories = { codex: ".agents", dsh: ".dsh", claude: ".claude" };
const chinese = document.documentElement.lang === "zh-CN";
const policyExample = document.getElementById("policy-example");
const samples = new URL(".", policyExample.href);

// This is an illustration with known operators. Real graphs must go through xslim plan.
function showPolicy(mode) {
  const quantizedOps = { static: ["Conv", "Relu"], dynamic: ["MatMul"], none: [] }[mode];
  const rules = [];
  if (quantizedOps.length) {
    rules.push({ id: "compute", match: { op_types: quantizedOps }, use: "int8" });
  }
  rules.push({ id: "output", match: { op_type: "Softmax" }, use: "fp32", locked: true });
  const config = {
    schema_version: 2,
    model_parameters: { onnx_model: "model.onnx" },
    precision_policy: { int8_mode: mode, default: "fp16", fallback: ["fp32"], rules },
  };
  for (const node of document.querySelectorAll(".graph li")) {
    const op = node.querySelector("span").textContent;
    const bit = node.querySelector("b");
    const precision = quantizedOps.includes(op) ? "int8" : op === "Softmax" ? "fp32" : "fp16";
    bit.dataset.precision = precision;
    bit.textContent = precision.toUpperCase();
  }
  policyExample.href = new URL((mode === "none" ? "float" : mode) + ".json", samples);
  document.querySelector(".policy [data-copy]").textContent = JSON.stringify(config, null, 2);
}
showPolicy("static");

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
      if (section.dataset.switch === "mode") showPolicy(value);
    });
  }
}

// Keep draft goals local, including paths and any user-supplied metric names.
for (const slot of document.querySelectorAll("[data-field]")) {
  const field = document.getElementById(slot.dataset.field);
  const update = () => { slot.textContent = field.value.trim() || field.placeholder; };
  update();
  field.addEventListener("input", update);
}

for (const button of document.querySelectorAll(".copy")) {
  const label = button.querySelector("span");
  const original = label.textContent;
  const icon = button.querySelector("use");
  let timer;
  button.addEventListener("click", async () => {
    const source = button.closest(".panel").querySelector("[data-copy]");
    try {
      // innerText omits the inactive goal template, even when both have been edited.
      await navigator.clipboard.writeText(source.innerText);
      label.textContent = chinese ? "已复制" : "Copied";
      icon.setAttribute("href", "#check");
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(source);
      selection.removeAllRanges();
      selection.addRange(range);
      label.textContent = chinese ? "请手动复制" : "Copy selection";
    }
    clearTimeout(timer);
    timer = setTimeout(() => {
      icon.setAttribute("href", "#copy");
      label.textContent = original;
    }, 2000);
  });
}

const header = document.querySelector("header");
const toggle = document.getElementById("toggle");
const language = document.querySelector(".language");
const links = [...document.querySelectorAll("nav a")];
const sections = links.map(link => document.querySelector(link.hash));
function setMenu(open) {
  header.classList.toggle("expanded", open);
  toggle.setAttribute("aria-expanded", open);
  toggle.querySelector("use").setAttribute("href", open ? "#close" : "#menu");
}
toggle.addEventListener("click", () => {
  const open = !header.classList.contains("expanded");
  setMenu(open);
  if (open) links[0].focus({ preventScroll: true });
});
header.addEventListener("focusout", event => {
  if (!header.contains(event.relatedTarget) && header.classList.contains("expanded")) setMenu(false);
});
document.addEventListener("click", event => {
  if (!toggle.contains(event.target) && header.classList.contains("expanded")) setMenu(false);
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && header.classList.contains("expanded")) {
    setMenu(false);
    toggle.focus();
  }
});

function updateNavigation() {
  header.classList.toggle("scrolled", window.scrollY > 12);
  const bottom = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2;
  const active = sections.filter(section => section.getBoundingClientRect().top <= 112).pop();
  for (const [index, link] of links.entries()) {
    if (bottom ? index === links.length - 1 : active === sections[index]) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
  language.hash = location.hash;
}
updateNavigation();
window.addEventListener("hashchange", updateNavigation);
window.addEventListener("scroll", updateNavigation, { passive: true });
window.addEventListener("resize", updateNavigation);

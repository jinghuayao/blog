// Copy the highlighted source column, excluding the separate line-number column.
for (const block of document.querySelectorAll("article .language-python")) {
  const button = block.querySelector(".code-header button");
  const source = block.querySelector(".rouge-code pre");
  if (!button || !source) continue;

  button.setAttribute("aria-label", "Copy code");
  let timer;
  button.addEventListener("click", async (event) => {
    event.stopImmediatePropagation();
    let copied = false;
    try {
      await navigator.clipboard.writeText(source.textContent);
      copied = true;
    } catch {
      const range = document.createRange();
      range.selectNodeContents(source);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      copied = document.execCommand("copy");
      if (copied) selection.removeAllRanges();
    }
    clearTimeout(timer);
    button.dataset.copyStatus = copied ? "Copied!" : "Code selected";
    button.setAttribute("aria-label", button.dataset.copyStatus);
    timer = setTimeout(() => {
      delete button.dataset.copyStatus;
      button.setAttribute("aria-label", "Copy code");
    }, 2000);
  }, true);
}

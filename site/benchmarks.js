// Without JS the seven figures remain visible and linkable.
const explorer = document.querySelector("[data-explorer]");
const tablist = explorer?.querySelector("[data-tabs]");
const tabs = tablist ? [...tablist.querySelectorAll("a[href^='#']")] : [];
const panels = tabs.map((tab) => document.getElementById(tab.hash.slice(1)));

if (tabs.length && panels.every(Boolean)) {
  const indexForHash = () => tabs.findIndex((tab) => tab.hash === location.hash);
  const select = (index, { focus = false, updateHash = false } = {}) => {
    tabs.forEach((tab, i) => {
      tab.tabIndex = i === index ? 0 : -1;
      tab.setAttribute("aria-selected", String(i === index));
      panels[i].hidden = i !== index;
    });
    if (updateHash) history.replaceState(null, "", tabs[index].hash);
    if (focus) tabs[index].focus({ preventScroll: true });
  };

  tablist.setAttribute("role", "tablist");
  tablist.setAttribute("aria-label", "Benchmark plots");
  tabs.forEach((tab, i) => {
    tab.setAttribute("role", "tab");
    tab.setAttribute("aria-controls", panels[i].id);
    panels[i].setAttribute("role", "tabpanel");
    panels[i].setAttribute("aria-labelledby", tab.id);
    panels[i].tabIndex = 0;
    tab.addEventListener("click", (event) => {
      event.preventDefault();
      select(i, { updateHash: true });
    });
    tab.addEventListener("keydown", (event) => {
      const next = {
        ArrowLeft: (i - 1 + tabs.length) % tabs.length,
        ArrowRight: (i + 1) % tabs.length,
        Home: 0,
        End: tabs.length - 1,
        " ": i,
      }[event.key];
      if (next === undefined) return;
      event.preventDefault();
      select(next, { focus: true, updateHash: true });
    });
  });
  select(Math.max(indexForHash(), 0));
  tablist.hidden = false;
  window.addEventListener("hashchange", () => {
    const index = indexForHash();
    if (index >= 0) select(index);
  });
}


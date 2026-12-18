"use strict";

const byId = id => document.getElementById(id);
const theme = byId("theme");
const dark = () => document.documentElement.dataset.theme === "dark";
theme.setAttribute("aria-pressed", dark());
theme.onclick = () => {
  const value = dark() ? "light" : "dark";
  document.documentElement.dataset.theme = value;
  theme.setAttribute("aria-pressed", dark());
  try { localStorage.setItem("rl4grid-theme", value); } catch {}
};

function showMenu(open) {
  byId("nav").classList.toggle("open", open);
  byId("shade").hidden = !open;
  byId("menu").setAttribute("aria-expanded", open);
}
byId("menu").onclick = () => showMenu(byId("shade").hidden);
byId("shade").onclick = () => showMenu(false);
matchMedia("(max-width:890px)").addEventListener("change", () => showMenu(false));

const dialog = document.querySelector("dialog");
const query = byId("query");
const results = byId("results");
function findSections() {
  const terms = query.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
  results.replaceChildren();
  const hits = [];
  for (const [href, title, heading, body, fields] of window.gridIndex) {
    const label = (title + " " + heading).toLowerCase();
    const content = body.toLowerCase();
    if (!terms.length && heading !== title) continue;
    if (!terms.every(t => label.includes(t) || content.includes(t))) continue;
    const score = terms.reduce((total, term) =>
      total + (fields.includes(term) ? 5 : heading.toLowerCase().includes(term) ? 3 :
        label.includes(term) ? 2 : fields.some(name => name.includes(term)) ? 1 : 0), 0);
    hits.push({href, title, heading, body, score, pos: content.indexOf(terms[0])});
  }
  hits.sort((a,b) => b.score - a.score);
  for (const hit of hits.slice(0,15)) {
    const a = document.createElement("a");
    a.href = hit.href;
    if (hit.heading !== hit.title) {
      const section = document.createElement("span");
      section.textContent = hit.title;
      a.append(section);
    }
    const heading = document.createElement("strong");
    heading.textContent = hit.heading;
    a.append(heading);
    if (terms.length) {
      const text = document.createElement("small");
      const start = Math.max(hit.pos - 46, 0);
      text.textContent = (start ? "…" : "") + hit.body.slice(start, start+126) +
        (start+126 < hit.body.length ? "…" : "");
      a.append(text);
    }
    a.onclick = () => dialog.close();
    results.append(a);
  }
  if (!hits.length) {
    const feedback = document.createElement("p");
    feedback.textContent = "No matches. Try “startup”, “reserve_delta” or “reward”.";
    results.append(feedback);
  }
}
query.oninput = findSections;
byId("search").onclick = () => {
  showMenu(false);
  query.value = "";
  findSections();
  dialog.showModal();
  query.focus();
};
byId("close").onclick = () => dialog.close();
dialog.onclick = e => { if (e.target === dialog) dialog.close(); };
document.addEventListener("keydown", e => {
  if (dialog.open) {
    if (e.key === "Escape") { e.preventDefault(); dialog.close(); return; }
    const item = document.activeElement;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const next = e.key === "ArrowDown" ?
        (results.contains(item) ? item.nextElementSibling : results.querySelector("a")) :
        (results.contains(item) ? item.previousElementSibling : null);
      (next || query).focus();
    } else if (item === query && e.key === "Enter") {
      e.preventDefault();
      results.querySelector("a")?.click();
    }
  } else if (e.key === "Escape") {
    showMenu(false);
  } else if (e.key === "/" || ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k")) {
    e.preventDefault();
    byId("search").click();
  }
});

document.querySelectorAll("pre").forEach(pre => {
  const button = document.createElement("button");
  button.textContent = "Copy";
  button.onclick = async () => {
    const code = pre.querySelector("code");
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent = "Copied";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      window.getSelection().removeAllRanges();
      window.getSelection().addRange(range);
      button.textContent = "Selected";
    }
    setTimeout(() => button.textContent = "Copy", 1800);
  };
  pre.append(button);
});

const sections = [...document.querySelectorAll("aside a")];
if (sections.length) {
  const update = () => {
    let current = sections[0];
    for (const a of sections) {
      if (byId(a.hash.slice(1)).getBoundingClientRect().top < 130) current = a;
    }
    if (innerHeight + scrollY >= document.documentElement.scrollHeight - 2)
      current = sections.at(-1);
    for (const a of sections) a.classList.toggle("here", a === current);
  };
  window.addEventListener("scroll", update, {passive:true});
  update();
}

function dispatchPlot(svg) {
  // Same analytic inputs and generator order as RL4Grid/demo.py.
  const points = Array.from({length:289}, (_,i) => {
    const angle = 2*Math.PI*i/288;
    const demand = 80 + 5*Math.sin(angle);
    const wind = 20 + 4*Math.cos(angle);
    return {demand, wind, thermal:demand-wind};
  });
  const slider = byId("frame");
  const left=27, right=19, top=14;
  let width, height;
  const x = i => left + width*i/288;
  const y = mw => top + height*(1-mw/100);
  const path = key => points.map((p,i) => x(i)+","+y(p[key])).join(" ");
  const time = i => String(Math.floor(i/12)).padStart(2,"0")+":"+String(i%12*5).padStart(2,"0");

  function update() {
    const i = Number(slider.value);
    const p = points[i];
    for (const key of ["demand","wind","thermal"])
      byId(key).textContent = p[key].toFixed(2)+" MW";
    byId("time").textContent = time(i);
    slider.setAttribute("aria-valuetext",time(i));
    byId("cursor").setAttribute("transform", "translate("+x(i)+" 0)");
    byId("total-dot").setAttribute("cy", y(p.demand));
    byId("wind-dot").setAttribute("cy", y(p.wind));
  }

  function draw() {
    width = svg.clientWidth-left-right;
    height = svg.clientHeight-top-28;
    if (width <= 0) return;
    const ticks = [0,25,50,75,100].map(mw =>
      '<path d="M'+left+' '+y(mw)+'h'+width+'" stroke="var(--grid)" stroke-dasharray="3 4"/>'+
      '<text x="'+(left-7)+'" y="'+(y(mw)+4)+'" text-anchor="end">'+mw+'</text>');
    const labels = [0,72,144,216,288].map(i =>
      '<text x="'+x(i)+'" y="'+(y(0)+19)+'" text-anchor="middle">'+time(i)+'</text>');
    const base = x(288)+","+y(0)+" "+left+","+y(0);
    svg.innerHTML = ticks.join("") + labels.join("") +
      '<polygon points="'+path("demand")+' '+base+'" fill="var(--gas)" opacity=".34"/>'+
      '<polygon points="'+path("wind")+' '+base+'" fill="var(--card)"/>'+
      '<polygon points="'+path("wind")+' '+base+'" fill="var(--wind)" opacity=".63"/>'+
      '<polyline points="'+path("wind")+'" fill="none" stroke="var(--wind)" stroke-width="2"/>'+
      '<polyline points="'+path("demand")+'" fill="none" stroke="var(--line)" stroke-width="2.5"/>'+
      '<g id="cursor" fill="var(--bg)" stroke="var(--line)" stroke-width="2">'+
      '<path d="M0 '+top+' v'+height+'" stroke-dasharray="4 4" stroke-width="1.4"/>'+
      '<circle id="total-dot" r="4.5"/><circle id="wind-dot" r="4.5" stroke="var(--wind)"/></g>';
    update();
  }
  function choose(e) {
    slider.value = Math.round(288*(e.clientX-svg.getBoundingClientRect().left-left)/width);
    update();
  }
  svg.onpointerdown = choose;
  svg.onpointermove = e => { if (e.buttons === 1) choose(e); };
  slider.oninput = update;
  new ResizeObserver(draw).observe(svg);
  draw();
}
if (byId("plot")) dispatchPlot(byId("plot"));

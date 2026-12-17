// theme toggle
document.getElementById('theme').addEventListener('click', function () {
  var t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = t;
  localStorage.setItem('theme', t);
});

// mobile menu
{
  const btn = document.getElementById('menu'), nav = document.getElementById('navlinks');
  const set = open => { nav.classList.toggle('open', open); btn.setAttribute('aria-expanded', open); btn.setAttribute('aria-label', open ? 'Close menu' : 'Open menu'); };
  btn.addEventListener('click', () => set(!nav.classList.contains('open')));
  nav.querySelectorAll('a').forEach(a => a.addEventListener('click', () => set(false)));
  document.addEventListener('keydown', e => { if (e.key === 'Escape') set(false); });
}

// project slider: swipe or scroll on touch, arrows, dots, arrow keys
{
  const track = document.querySelector('.track');
  const slides = [...track.querySelectorAll('.slide')];
  const dotsBox = document.querySelector('.dots');
  const prev = document.querySelector('.arrow.prev'), next = document.querySelector('.arrow.next');
  let cur = 0;
  const dots = slides.map((s, i) => {
    const d = document.createElement('button');
    d.className = 'dot'; d.type = 'button'; d.setAttribute('role', 'tab');
    d.setAttribute('aria-label', s.querySelector('h3').textContent);
    d.addEventListener('click', () => go(i));
    dotsBox.appendChild(d);
    return d;
  });
  function go(i) {
    i = Math.max(0, Math.min(slides.length - 1, i));
    track.scrollTo({ left: slides[i].offsetLeft - track.offsetLeft - 2, behavior: 'smooth' });
  }
  function mark(i) {
    cur = i;
    dots.forEach((d, k) => d.setAttribute('aria-selected', k === i));
    prev.disabled = i === 0; next.disabled = i === slides.length - 1;
  }
  prev.addEventListener('click', () => go(cur - 1));
  next.addEventListener('click', () => go(cur + 1));
  track.addEventListener('keydown', e => {
    if (e.key === 'ArrowRight') { e.preventDefault(); go(cur + 1); }
    if (e.key === 'ArrowLeft') { e.preventDefault(); go(cur - 1); }
  });
  const so = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) mark(slides.indexOf(e.target));
  }), { root: track, threshold: 0.6 });
  slides.forEach(s => so.observe(s));
  mark(0);
}

// play videos only while visible (saves data and CPU); respect reduced motion
var reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
var io = new IntersectionObserver(function (entries) {
  entries.forEach(function (e) {
    var v = e.target;
    if (e.isIntersecting && !reduce) {
      if (v.preload === 'none') v.preload = 'auto';
      var p = v.play(); if (p) p.catch(function () {});
    } else {
      v.pause();
    }
  });
}, { threshold: 0.25 });
document.querySelectorAll('video').forEach(function (v) {
  io.observe(v);
  if (reduce) { v.controls = true; }
});

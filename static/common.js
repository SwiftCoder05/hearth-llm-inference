// Shared by every page: top navigation, animated background, scroll reveal
(() => {
  const nav = document.createElement('nav');
  nav.className = 'topnav';
  nav.innerHTML = '<a class="brand" href="/">🔥 <span>Hearth</span></a>' +
    [['/', 'Home'], ['/chat', 'Chat'], ['/dashboard', 'Dashboard'], ['/benchmarks', 'Benchmarks'], ['/how', 'How it works']]
      .map(([href, name]) => `<a class="tab${location.pathname === href || (href === '/chat' && location.pathname === '/ui') ? ' active' : ''}" href="${href}">${name}</a>`).join('');
  document.body.prepend(nav);

  const observer = new IntersectionObserver(entries => entries.forEach(e => e.isIntersecting && e.target.classList.add('in')), { threshold: .12 });
  document.querySelectorAll('.reveal').forEach(n => observer.observe(n));

  // Drifting particle network
  const canvas = document.createElement('canvas');
  canvas.id = 'bg';
  document.body.prepend(canvas);
  const ctx = canvas.getContext('2d');
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const mouse = { x: -999, y: -999 };
  let dots = [];
  function resize() {
    canvas.width = innerWidth; canvas.height = innerHeight;
    dots = Array.from({ length: Math.min(90, innerWidth / 16) }, () => ({
      x: Math.random() * innerWidth, y: Math.random() * innerHeight,
      vx: (Math.random() - .5) * .35, vy: (Math.random() - .5) * .35 }));
    draw();
  }
  function draw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (const [x, y, color] of [[.15, .2, '109,94,252'], [.85, .75, '34,211,238']]) {
      const glow = ctx.createRadialGradient(canvas.width * x, canvas.height * y, 0, canvas.width * x, canvas.height * y, canvas.width * .45);
      glow.addColorStop(0, `rgba(${color},.13)`); glow.addColorStop(1, `rgba(${color},0)`);
      ctx.fillStyle = glow; ctx.fillRect(0, 0, canvas.width, canvas.height);
    }
    dots.forEach((d, i) => {
      d.x = (d.x + d.vx + canvas.width) % canvas.width;
      d.y = (d.y + d.vy + canvas.height) % canvas.height;
      ctx.fillStyle = 'rgba(160,150,255,.6)';
      ctx.fillRect(d.x, d.y, 2, 2);
      for (const o of [...dots.slice(i + 1), mouse]) {
        const dist = Math.hypot(d.x - o.x, d.y - o.y);
        if (dist < 130) {
          ctx.strokeStyle = `rgba(139,124,255,${(1 - dist / 130) * .25})`;
          ctx.beginPath(); ctx.moveTo(d.x, d.y); ctx.lineTo(o.x, o.y); ctx.stroke();
        }
      }
    });
  }
  function loop() { draw(); requestAnimationFrame(loop); }
  addEventListener('resize', resize);
  addEventListener('mousemove', e => { mouse.x = e.clientX; mouse.y = e.clientY; });
  resize();
  if (!still) loop();
})();

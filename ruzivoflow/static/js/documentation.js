/* Documentation pages: search, "On this page" highlighting, screenshot zoom. */
(function () {
  // ---- Search (Alpine component). Loads /documentation/index.json once, on first focus.
  // Ranking mirrors the Vue docs: exact title, title prefix, title contains, text contains.
  document.addEventListener('alpine:init', function () {
    let entries = null;
    let pending = null;

    function fetchIndex() {
      if (entries) return Promise.resolve(entries);
      if (!pending) {
        pending = fetch('/documentation/index.json', { headers: { Accept: 'application/json' } })
          .then(function (r) { return r.json(); })
          .then(function (data) {
            entries = data.pages.map(function (p) {
              return {
                url: new URL(p.url).pathname,
                title: p.title,
                section: p.doc_type === 'node' ? (p.category || 'Node Reference') : p.section_title,
                excerpt: p.description,
                titleLower: p.title.toLowerCase(),
                textLower: (p.description + ' ' + p.text).toLowerCase(),
              };
            });
            return entries;
          })
          .catch(function () { pending = null; return []; });
      }
      return pending;
    }

    window.Alpine.data('docSearch', function () {
      return {
        query: '',
        open: false,
        loaded: false,
        active: 0,
        all: [],
        load: function () {
          const self = this;
          fetchIndex().then(function (list) { self.all = list; self.loaded = true; });
        },
        get results() {
          const q = this.query.trim().toLowerCase();
          if (!q) return [];
          const ranked = [];
          this.all.forEach(function (e) {
            let rank = -1;
            if (e.titleLower === q) rank = 0;
            else if (e.titleLower.startsWith(q)) rank = 1;
            else if (e.titleLower.includes(q)) rank = 2;
            else if (e.textLower.includes(q)) rank = 3;
            if (rank >= 0) ranked.push({ rank: rank, e: e });
          });
          ranked.sort(function (a, b) { return a.rank - b.rank || a.e.title.localeCompare(b.e.title); });
          return ranked.slice(0, 8).map(function (r) { return r.e; });
        },
        move: function (step) {
          const n = this.results.length;
          if (n) this.active = (this.active + step + n) % n;
        },
        go: function () {
          const hit = this.results[this.active] || this.results[0];
          if (hit) window.location.href = hit.url;
        },
      };
    });
  });

  // ---- "On this page": highlight the section currently in view.
  const links = Array.prototype.slice.call(document.querySelectorAll('[data-toc-link]'));
  if (links.length && 'IntersectionObserver' in window) {
    const byId = {};
    links.forEach(function (a) { byId[a.dataset.tocLink] = a; });
    const targets = links.map(function (a) { return document.getElementById(a.dataset.tocLink); }).filter(Boolean);
    const visible = new Set();
    const observer = new IntersectionObserver(function (items) {
      items.forEach(function (it) {
        if (it.isIntersecting) visible.add(it.target.id); else visible.delete(it.target.id);
      });
      const current = targets.find(function (t) { return visible.has(t.id); });
      if (!current) return;
      links.forEach(function (a) { a.classList.toggle('is-active', a.dataset.tocLink === current.id); });
    }, { rootMargin: '-90px 0px -60% 0px' });
    targets.forEach(function (t) { observer.observe(t); });
  }

  // ---- Screenshots open full size.
  const dialog = document.getElementById('doc-zoom');
  if (dialog && typeof dialog.showModal === 'function') {
    const img = dialog.querySelector('img');
    document.addEventListener('click', function (event) {
      const shot = event.target.closest('.doc-shot');
      if (!shot) return;
      img.src = shot.currentSrc || shot.src;
      img.alt = shot.alt;
      dialog.showModal();
    });
    dialog.addEventListener('click', function (event) {
      if (event.target === dialog || event.target === img) dialog.close();
    });
  }
})();

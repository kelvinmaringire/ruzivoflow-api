/*
 * Scroll-in reveal, the Django-template twin of the Vue app's `v-reveal`.
 * Mark an element with `data-reveal`, or `data-reveal="120"` for a stagger
 * delay in ms. Loaded at the end of <body> so elements are hidden before
 * first paint; without JS, or with reduced motion, everything just shows.
 */
(() => {
    const els = document.querySelectorAll('[data-reveal]:not(.reveal-done)');
    if (!('IntersectionObserver' in window) || matchMedia('(prefers-reduced-motion: reduce)').matches) return;

    const ease = 'cubic-bezier(0.22, 0.61, 0.36, 1)';
    const observer = new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
            if (!entry.isIntersecting) return;
            const el = entry.target;
            observer.unobserve(el);
            el.style.transition = `opacity 700ms ${ease}, transform 700ms ${ease}`;
            el.style.transitionDelay = `${Number(el.dataset.reveal) || 0}ms`;
            el.classList.remove('reveal-pending');
            el.classList.add('reveal-done');
            // Hand transitions back to the element's own hover classes once it's in.
            setTimeout(() => {
                el.style.transition = '';
                el.style.transitionDelay = '';
            }, 750 + (Number(el.dataset.reveal) || 0));
        });
    }, { threshold: 0.15, rootMargin: '0px 0px -60px 0px' });

    els.forEach((el) => {
        el.classList.add('reveal-pending');
        observer.observe(el);
    });
})();

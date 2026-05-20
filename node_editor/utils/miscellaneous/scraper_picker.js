/**
 * Legacy in-page picker — deprecated.
 * Interactive sessions use the accessibility element_registry + target_id protocol.
 * This file is kept as a no-op stub for any stale init_script references.
 */
(function () {
  if (window.__ruzivoPickerBootstrapped) return;
  window.__ruzivoPickerBootstrapped = true;
  window.__ruzivoSetPickerActive = function () {};
})();

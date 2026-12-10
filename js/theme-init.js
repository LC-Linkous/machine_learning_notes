// Runs before the first paint (a classic script in <head>, not a module) so a dark-mode visit
// doesn't flash white. It is a file rather than an inline script because the pages' Content
// Security Policy only allows scripts from this site. js/site.js owns the toggle afterwards.
(function () {
  var root = document.documentElement;
  root.classList.add('js');
  var t = null;
  try { t = localStorage.getItem('ml-notes-theme'); } catch (e) { /* storage blocked */ }
  if (t !== 'dark' && t !== 'light') t = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  root.dataset.theme = t;
}());

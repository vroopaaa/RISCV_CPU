// The diagram on about.html: shows one part's text at a time. Without this
// script all four texts are visible and the diagram's links jump to them.
(function () {
  "use strict";
  var links = document.querySelectorAll("#diagram svg a");
  var texts = document.querySelectorAll("#diagram .part-text");

  function show(link) {
    var id = link.getAttribute("href").slice(1);
    links.forEach(function (other) {
      if (other === link) other.setAttribute("aria-current", "true");
      else other.removeAttribute("aria-current");
    });
    texts.forEach(function (text) { text.hidden = text.id !== id; });
  }
  links.forEach(function (link) {
    link.addEventListener("click", function (event) { event.preventDefault(); show(link); });
  });
  show(links[0]);
})();

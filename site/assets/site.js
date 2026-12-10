// Shared by every page. The pages work without it.
(function () {
  "use strict";

  // Phones: fold the menu behind a button.
  var header = document.querySelector(".top-in");
  var menu = header && header.querySelector("nav");
  if (menu) {
    var button = document.createElement("button");
    button.type = "button";
    button.className = "menu-button";
    button.textContent = "Menu";
    button.setAttribute("aria-expanded", "false");
    button.addEventListener("click", function () {
      var open = header.classList.toggle("open");
      button.setAttribute("aria-expanded", open ? "true" : "false");
    });
    header.insertBefore(button, menu);
    header.classList.add("has-menu-button");
  }
})();

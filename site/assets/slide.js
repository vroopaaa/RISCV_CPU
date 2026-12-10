// architecture.html: full screen with the button or the f key.
(function () {
  "use strict";
  var stage = document.getElementById("stage");
  function toggle() {
    if (document.fullscreenElement) document.exitFullscreen();
    else if (stage.requestFullscreen) stage.requestFullscreen();
  }
  // Some browsers (iPhones, for one) can't show an element full screen.
  if (!document.fullscreenEnabled) return;
  document.querySelector(".slide-tools").hidden = false;
  document.getElementById("fullscreen").addEventListener("click", toggle);
  document.addEventListener("keydown", function (event) {
    if (event.key === "f" && !event.ctrlKey && !event.metaKey && !event.altKey) toggle();
  });
})();

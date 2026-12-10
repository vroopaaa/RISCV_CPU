// The figure on code/gpu.html: how N items are split into blocks and SMs.
// planWork() follows Workforce::Workforce() in 32I/src/Workforce.cpp and
// GridLauncher::pick_sm(); site/tools/check_workforce.mjs compares it with both.
(function (root) {
  "use strict";
  var WARP = 32;

  function planWork(n, numSms, threadsPerSm) {
    numSms = numSms || 4;
    threadsPerSm = threadsPerSm || 128;
    var perSm = Math.ceil(Math.ceil(n / numSms) / WARP) * WARP;      // in whole warps
    var blockSize = Math.min(perSm, threadsPerSm);
    var numBlocks = n > 0 ? Math.ceil(n / blockSize) : 0;
    var busy = [], blocks = [];
    for (var s = 0; s < numSms; s++) busy.push(0);
    for (var k = 0; k < numBlocks; k++) {
      var first = k * blockSize, count = Math.min(blockSize, n - first);
      var sm = 0;                                                    // free first, lowest on a tie
      for (var i = 1; i < numSms; i++) if (busy[i] < busy[sm]) sm = i;
      busy[sm] += Math.ceil(count / WARP);                           // every warp costs the same here
      blocks.push({ first: first, count: count, sm: sm });
    }
    return { blockSize: n > 0 ? blockSize : 0, numBlocks: numBlocks, blocks: blocks };
  }

  root.RSVP_WORKFORCE = { planWork: planWork };
  if (typeof document === "undefined") return;

  var MOST = 1000000, DRAWN = 64;
  var $ = function (id) { return document.getElementById(id); };
  function grouped(value) { return value.toLocaleString("en-US"); }

  function draw() {
    var typed = $("work-n").value.replace(/[\s,]/g, ""), n = Number(typed);
    var columns = document.querySelectorAll("#work-sms .work-list");
    columns.forEach(function (column) { column.textContent = ""; });
    if (!/^\d+$/.test(typed) || n < 1 || n > MOST) {
      $("work-message").textContent = "Type a whole number from 1 to " + grouped(MOST) + ".";
      return;
    }
    var plan = planWork(n);
    plan.blocks.slice(0, DRAWN).forEach(function (block, k) {
      var warps = Math.ceil(block.count / WARP), idle = warps * WARP - block.count;
      var box = document.createElement("li");
      box.className = "work-block";
      box.innerHTML = "<b></b><span></span>";
      box.querySelector("b").textContent = "Block " + k;
      box.querySelector("span").textContent = "items " + grouped(block.first) + "–" + grouped(block.first + block.count - 1) +
        " · " + (warps === 1 ? "1 warp" : warps + " warps") + (idle ? ", " + idle + " lanes off" : "");
      columns[block.sm].appendChild(box);
    });
    $("work-message").textContent = (n === 1 ? "1 item makes " : grouped(n) + " items make ") +
      (plan.numBlocks === 1 ? "1 block" : grouped(plan.numBlocks) + " blocks") + " of up to " + plan.blockSize + " items." +
      (plan.numBlocks > DRAWN ? " The first " + DRAWN + " are drawn." : "");
  }

  $("work-n").addEventListener("input", draw);
  document.querySelectorAll("#work-live [data-n]").forEach(function (button) {
    button.addEventListener("click", function () { $("work-n").value = button.dataset.n; draw(); });
  });
  $("work-static").hidden = true;
  $("work-live").hidden = false;
  draw();
})(typeof window === "undefined" ? globalThis : window);

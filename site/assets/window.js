// The figure on code/superscalar.html: which instructions run in the same cycle.
// issueGroup() follows CPU::hazard_scan() in 32I/src/CPU.cpp rule by rule;
// site/tools/check_window.mjs compares it with the emulator at every width.
(function (root) {
  "use strict";

  // rd: the register written, or null. uses: the registers read. cls: the
  // memory port it needs, or null. Same order as site/tools/window_example.c.
  var EXAMPLE = [
    { text: "lw a1,0(t0)", says: "load a number into a1", rd: "a1", uses: ["t0"], cls: null },
    { text: "lw a2,4(t0)", says: "load the next one into a2", rd: "a2", uses: ["t0"], cls: null },
    { text: "li t1,10", says: "put 10 in t1", rd: "t1", uses: [], cls: null },
    { text: "add a3,a1,a2", says: "a3 = a1 + a2", rd: "a3", uses: ["a1", "a2"], cls: null },
    { text: "mul a4,a3,t1", says: "a4 = a3 × t1", rd: "a4", uses: ["a3", "t1"], cls: null },
    { text: "sw a3,8(t0)", says: "store a3 in memory", rd: null, uses: ["t0", "a3"], cls: "store" },
    { text: "sw a2,12(t0)", says: "store a2 in memory", rd: null, uses: ["t0", "a2"], cls: "store" },
    { text: "addi t0,t0,4", says: "move the address on by 4", rd: "t0", uses: ["t0"], cls: null },
    { text: "li a5,1", says: "put 1 in a5", rd: "a5", uses: [], cls: null },
    { text: "jal t2,next", says: "jump to the next line", rd: "t2", uses: [], cls: null, jump: true },
    { text: "add a6,a4,a5", says: "a6 = a4 + a5", rd: "a6", uses: ["a4", "a5"], cls: null },
    { text: "xor a7,a6,a3", says: "a7 = a6 xor a3", rd: "a7", uses: ["a6", "a3"], cls: null }
  ];

  // How many instructions from `start` run together, and the rule that stopped
  // the group: "raw", "port", "jump", "launch", "width", or "end" of the program.
  // `needs` is the register or port the next instruction is waiting for.
  function issueGroup(instrs, start, width) {
    var fetched = Math.min(width, instrs.length - start);
    for (var i = 0; i < fetched; i++) {
      var me = instrs[start + i];
      if (me.launch) return { count: i > 0 ? i : 1, reason: "launch" };
      for (var j = 0; j < i; j++) {
        var written = instrs[start + j].rd;
        if (written && written !== "zero" && me.uses.indexOf(written) >= 0)
          return { count: i, reason: "raw", needs: written, from: start + j };
      }
      if (me.cls)
        for (var k = 0; k < i; k++)
          if (instrs[start + k].cls === me.cls) return { count: i, reason: "port", needs: me.cls, from: start + k };
      if (me.jump) return { count: i + 1, reason: "jump" };
    }
    return { count: fetched, reason: start + fetched === instrs.length ? "end" : "width" };
  }

  root.RSVP_WINDOW = { issueGroup: issueGroup, EXAMPLE: EXAMPLE };
  if (typeof document === "undefined") return;

  var $ = function (id) { return document.getElementById(id); };
  var at = 0, cycle = 0;

  EXAMPLE.forEach(function (instruction) {
    var row = document.createElement("li");
    row.innerHTML = "<code></code><span></span><b></b>";
    row.querySelector("code").textContent = instruction.text;
    row.querySelector("span").textContent = instruction.says;
    $("window-list").appendChild(row);
  });
  var rows = $("window-list").children;

  function plural(n) { return n === 1 ? "1 instruction" : n + " instructions"; }

  function why(group, next, width) {
    var waiting = next ? next.text.split(",")[0] : "";
    var name = "<code>" + waiting + "</code>";
    if (group.reason === "raw") return "The next one, " + name + ", has to wait: it needs <code>" + group.needs + "</code>, which this group is still working out.";
    if (group.reason === "port") return "The next one, " + name + ", has to wait: only one store can reach memory per cycle, and this group already has one.";
    if (group.reason === "jump") return "The jump ends the group, because what comes next depends on where it goes.";
    if (group.reason === "width") return "The group is full: this CPU runs at most " + width + " per cycle.";
    return "That was the last one: 12 instructions in " + cycle + " cycles.";
  }

  function reset() {
    at = 0;
    cycle = 0;
    for (var i = 0; i < rows.length; i++) { rows[i].className = ""; rows[i].querySelector("b").textContent = ""; }
    $("window-next").disabled = false;
    $("window-why").innerHTML = "Press Next cycle to run the first group.";
  }

  function step() {
    var width = Number($("window-width").value);
    var group = issueGroup(EXAMPLE, at, width);
    cycle++;
    for (var i = 0; i < rows.length; i++) {
      if (i < at) rows[i].className = "done";
      else if (i < at + group.count) { rows[i].className = "done now"; rows[i].querySelector("b").textContent = "cycle " + cycle; }
    }
    at += group.count;
    $("window-why").innerHTML = "<strong>Cycle " + cycle + ": " + plural(group.count) + ".</strong> " + why(group, EXAMPLE[at], width);
    $("window-next").disabled = at === EXAMPLE.length;
  }

  $("window-next").addEventListener("click", step);
  $("window-reset").addEventListener("click", reset);
  $("window-width").addEventListener("change", reset);
  $("window-static").hidden = true;
  $("window-live").hidden = false;
  reset();
})(typeof window === "undefined" ? globalThis : window);

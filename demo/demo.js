// The demo page. engine.js and recorded.js are loaded first; a program's file
// is loaded when it is chosen. Everything here also works from file://.
var RSVP_PROGRAMS = {};

(function () {
  "use strict";
  var MAX_CYCLES = 50000000;
  var ABI = ["zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5",
    "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6"];
  var $ = function (id) { return document.getElementById(id); };

  var worker = null;      // the run in progress, if any
  var current = 0;        // goes up with every run, stop or change; older answers are ignored

  function setState(state) {
    document.body.dataset.run = state;
    $("stop").disabled = state !== "running";
  }
  function picked(name) { return document.querySelector("input[name=" + name + "]:checked").value; }
  function hex(value) { return "0x" + (value >>> 0).toString(16).padStart(8, "0"); }
  function grouped(value) { return value.toLocaleString("en-US"); }
  function modeName(width) { return width ? "superscalar, up to " + width + " per cycle" : "scalar"; }

  function loadProgram(id) {
    return new Promise(function (resolve, reject) {
      if (RSVP_PROGRAMS[id]) { resolve(RSVP_PROGRAMS[id]); return; }
      var script = document.createElement("script");
      script.src = "demo/programs/" + id + ".js";
      script.onload = function () { resolve(RSVP_PROGRAMS[id]); };
      script.onerror = function () { reject(new Error("the program’s file did not load")); };
      document.head.appendChild(script);
    });
  }

  // Ends whatever is running and empties the result.
  function reset() {
    current++;
    if (worker) { worker.terminate(); worker = null; }
    $("result-title").textContent = "Result";
    $("cycles").textContent = "–";
    $("a0").textContent = "–";
    $("a0").className = "";
    $("output").textContent = "";
    $("registers").textContent = "";
    $("status").textContent = "Press Run to start.";
    setState("idle");
  }

  function showRegisters(regs) {
    $("registers").textContent = "";
    regs.forEach(function (value, n) {
      var cell = document.createElement("div");
      cell.innerHTML = "<span>x" + n + " · " + ABI[n] + "</span> <code></code>";
      cell.querySelector("code").textContent = hex(value).slice(2);
      $("registers").appendChild(cell);
    });
  }

  function showResult(program, result) {
    $("cycles").textContent = grouped(result.cycles);
    if (!program) {                       // its file didn't load, so there is nothing to compare with
      $("a0").textContent = hex(result.regs[10]);
      showRegisters(result.regs);
      return;
    }
    var right = result.regs[10] === program.expectedA0;
    $("a0").textContent = hex(result.regs[10]) + (right ? " as expected" : ", expected " + hex(program.expectedA0));
    $("a0").className = right ? "good" : "bad";
    showRegisters(result.regs);
  }

  function addToHistory(id, width, cycles) {
    var row = $("history").tBodies[0].insertRow();
    var name = document.querySelector("input[name=program][value=" + id + "] + span b").textContent;
    var scalar = RSVP_RECORDED[id].scalar.cycles;
    [name, modeName(width), grouped(cycles), (scalar / cycles).toFixed(2) + "× as fast"].forEach(function (text, i) {
      var cell = row.insertCell();
      cell.textContent = text;
      if (i > 1) cell.className = "num";
    });
    $("history-empty").hidden = true;
  }

  // When the emulator can't run here: say why, and show what the normal emulator gave.
  function showRecorded(program, id, width, why) {
    if (worker) { worker.terminate(); worker = null; }
    // Only these widths were recorded; use the widest one not above the chosen width.
    var mode = "scalar", used = 0;
    if (width) [1, 2, 4, 10].forEach(function (w) { if (w <= width) { mode = "w" + w; used = w; } });
    $("result-title").textContent = "Recorded result";
    $("status").textContent = "The emulator could not run here: " + why + ". This is the result recorded on the normal emulator, " + modeName(used) + ".";
    var result = typeof RSVP_RECORDED === "undefined" ? null : RSVP_RECORDED[id][mode];
    if (result) {
      $("output").textContent = result.output || "(this program prints nothing)";
      showResult(program, result);
    }
    setState("error");
  }

  function start() {
    reset();
    var run = current, id = picked("program");
    var width = picked("mode") === "superscalar" ? Number($("width").value) : 0;
    setState("running");
    $("result-title").textContent = document.querySelector("input[name=program]:checked + span b").textContent + ", " + modeName(width);
    $("status").textContent = "Running…";
    loadProgram(id).then(function (program) {
      if (run !== current) return;
      if (typeof RSVP_ENGINE === "undefined") {
        showRecorded(program, id, width, "the emulator’s file did not load");
        return;
      }
      if (typeof WebAssembly === "undefined" || typeof Worker === "undefined") {
        showRecorded(program, id, width, "it has no WebAssembly support");
        return;
      }
      // A worker made from text works from file://, where a worker file doesn't.
      var address = URL.createObjectURL(new Blob([RSVP_ENGINE], { type: "text/javascript" }));
      worker = new Worker(address);
      URL.revokeObjectURL(address);
      worker.onerror = function (event) { if (run === current) showRecorded(program, id, width, event.message || "the worker failed"); };
      worker.onmessage = function (event) {
        if (run !== current) return;
        var message = event.data;
        if (message.type === "output") {
          $("output").textContent += message.text;
          $("output").scrollTop = $("output").scrollHeight;
        } else if (message.type === "progress") {
          $("cycles").textContent = grouped(message.cycles);
        } else if (message.type === "error") {
          showRecorded(program, id, width, message.message);
        } else if (message.type === "done") {
          worker.terminate();
          worker = null;
          showResult(program, message);
          if (!$("output").textContent) $("output").textContent = "(this program prints nothing)";
          if (message.errors) $("output").textContent += "\n" + message.errors;
          var seconds = message.ms < 1000 ? Math.max(1, Math.round(message.ms)) + " ms" : (message.ms / 1000).toFixed(1) + " s";
          $("status").textContent = message.halted ? "Finished. It took " + seconds + " on this computer."
            : "Stopped at the cycle limit of " + grouped(MAX_CYCLES) + " cycles.";
          if (message.halted) addToHistory(id, width, message.cycles);
          setState("done");
        }
      };
      var binary = atob(program.bin), bytes = new Uint8Array(binary.length);
      for (var i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
      worker.postMessage({ bin: bytes.buffer, superscalar: width > 0, width: width, maxCycles: MAX_CYCLES }, [bytes.buffer]);
    }).catch(function (problem) {
      if (run === current) showRecorded(null, id, width, problem.message);
    });
  }

  function showProgram() {
    var id = picked("program");
    $("note").textContent = "";
    $("source").textContent = "";
    loadProgram(id).then(function (program) {
      if (picked("program") !== id) return;
      $("note").textContent = program.note;
      $("source").textContent = program.source;
      $("source").scrollTop = 0;
    }).catch(function () { $("note").textContent = "The program file could not be loaded."; });
  }

  $("controls").addEventListener("submit", function (event) { event.preventDefault(); start(); });
  $("stop").addEventListener("click", reset);
  $("program").addEventListener("change", function () { reset(); showProgram(); });
  $("mode").addEventListener("change", function () { $("width").disabled = picked("mode") !== "superscalar"; });
  $("width").addEventListener("input", function () { $("width-value").textContent = $("width").value; });

  // The form has autocomplete="off", so after Back or a reload it starts fresh
  // instead of being changed by the browser behind this script.
  $("width").disabled = picked("mode") !== "superscalar";
  $("width-value").textContent = $("width").value;
  reset();
  showProgram();
})();

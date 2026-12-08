(function(){
  "use strict";

  var lang = window.MT_LANG === "en" ? "en" : "cn";

  var T = {
    cn: {
      tagline: "LLM-SMDX-web",
      placeholder: "说点什么",
      send: "发送",
      sending: "正在生成",
      you: "你",
      model: "模型",
      empty: "无消息",
      ready: "就绪",
      busy: "生成中",
      offline: "无法连接服务",
      clear: "清空",
      streamOn: "流式:开",
      streamOff: "流式:关",
      errNet: "没能连上服务",
      errBusy: "正在生成",
      errApi: "服务错误"
    },
    en: {
      tagline: "LLM-SMDX-web",
      placeholder: "Say something",
      send: "Send",
      sending: "Generating",
      you: "You",
      model: "Model",
      empty: "No messages",
      ready: "Ready",
      busy: "Generating",
      offline: "Server unreachable",
      clear: "Clear",
      streamOn: "Stream:on",
      streamOff: "Stream:off",
      errNet: "Couldn't reach the server",
      errBusy: "Generating",
      errApi: "Server error"
    }
  }[lang];

  var log    = document.getElementById("log");
  var form   = document.getElementById("form");
  var input  = document.getElementById("input");
  var send   = document.getElementById("send");
  var clear  = document.getElementById("clear");
  var streamBtn = document.getElementById("stream");
  var status = document.getElementById("status");
  var streaming = false;

  document.getElementById("tagline").textContent = T.tagline;
  input.placeholder = T.placeholder;
  send.textContent = T.send;
  clear.textContent = T.clear;
  status.textContent = T.ready;
  streamBtn.textContent = T.streamOff;
  streamBtn.setAttribute("aria-pressed", "false");

  streamBtn.addEventListener("click", function(){
    streaming = !streaming;
    streamBtn.textContent = streaming ? T.streamOn : T.streamOff;
    streamBtn.setAttribute("aria-pressed", streaming ? "true" : "false");
    input.focus();
  });

  fetch("/model").then(function(r){ return r.ok ? r.json() : null; })
    .then(function(j){
      var name = j && (j.id || j.name);
      if(name) document.getElementById("modelname").textContent = name;
    }).catch(function(){});

  function emptyState(){
    if(!log.querySelector(".msg")){
      var e = document.createElement("div");
      e.className = "empty";
      e.textContent = T.empty;
      log.appendChild(e);
    }
  }
  emptyState();

  function add(who, text){
    var old = log.querySelector(".empty");
    if(old) old.remove();
    var box = document.createElement("div");
    box.className = "msg " + who;
    var label = document.createElement("span");
    label.className = "who";
    label.textContent = who === "user" ? T.you : T.model;
    var body = document.createElement("div");
    body.className = "body";
    body.textContent = text;
    box.appendChild(label);
    box.appendChild(body);
    var rate = null;
    if(who === "bot"){
      rate = document.createElement("div");
      rate.className = "rate";
      box.appendChild(rate);
    }
    log.appendChild(box);
    log.scrollTop = log.scrollHeight;
    return { body: body, rate: rate };
  }

  function setBusy(on){
    send.disabled = on;
    send.textContent = on ? T.sending : T.send;
    status.textContent = on ? T.busy : T.ready;
  }

  function runStream(resp, out){
    var reader = resp.body.getReader();
    var decoder = new TextDecoder("utf-8");
    var buf = "";
    function pump(){
      return reader.read().then(function(res){
        if(res.done) return;
        buf += decoder.decode(res.value, { stream: true });
        var parts = buf.split("\n\n");
        buf = parts.pop();
        for(var i = 0; i < parts.length; i++){
          var block = parts[i];
          var lines = block.split("\n");
          var payload = "";
          for(var k = 0; k < lines.length; k++){
            if(lines[k].indexOf("data:") === 0)
              payload += lines[k].slice(5).replace(/^ /, "");
          }
          if(!payload) continue;
          if(payload === "[DONE]") return;
          var j;
          try { j = JSON.parse(payload); } catch(e){ continue; }
          if(j.error){ out.body.textContent = T.errApi; continue; }
          var s = j.choices && j.choices[0];
          var piece = s ? (s.text !== undefined ? s.text :
                           (s.delta && s.delta.content) || "") : "";
          if(piece) out.body.textContent += piece;
          var tps = j.usage && j.usage.tokens_per_second;
          if(tps && tps > 0) out.rate.textContent = Number(tps).toFixed(1) + " tok/s";
          log.scrollTop = log.scrollHeight;
        }
        return pump();
      });
    }
    return pump();
  }

  form.addEventListener("submit", function(ev){
    ev.preventDefault();
    var text = input.value.trim();
    if(!text || send.disabled) return;

    add("user", text);
    input.value = "";
    setBusy(true);
    var out = add("bot", "");

    fetch("/v1/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: text, max_tokens: 512, stream: streaming })
    }).then(function(r){
      if(r.status === 503) throw new Error("busy");
      if(!r.ok) throw new Error("api");
      if(streaming) return runStream(r, out);
      return r.json().then(function(j){
        var s = j && j.choices && j.choices[0];
        var txt = s ? (s.text !== undefined ? s.text : (s.message && s.message.content) || "") : "";
        out.body.textContent = txt || T.errApi;
        var tps = j && j.usage && j.usage.tokens_per_second;
        if(tps && tps > 0) out.rate.textContent = Number(tps).toFixed(1) + " tok/s";
      });
    }).catch(function(e){
      out.body.textContent = e.message === "busy" ? T.errBusy :
                             e.message === "api"  ? T.errApi  : T.errNet;
      status.textContent = T.offline;
    }).then(function(){
      setBusy(false);
      input.focus();
    });
  });

  clear.addEventListener("click", function(){
    log.innerHTML = "";
    emptyState();
    status.textContent = T.ready;
    input.focus();
  });
})();

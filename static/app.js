const $ = (id) => document.getElementById(id);
const pw = $("pw");
let timer;

$("toggle").onclick = () => {
  const hidden = pw.type === "password";
  pw.type = hidden ? "text" : "password";
  $("toggle").textContent = hidden ? "Hide" : "Show";
};

const MESSAGES = {
  Weak: "Yikes. A toddler could guess that. 😬",
  Medium: "Not bad, but a determined hacker would not sweat. 🙂",
  Strong: "Fortress! Nice work. 💪",
};
const COLORS = { Weak: "#e5484d", Medium: "#f5a524", Strong: "#30a46c" };

function reset() {
  $("result").hidden = true;
  $("fill").style.width = "0";
  $("lock").className = "lock";
  $("msg").textContent = "Type a password. I promise not to judge... much. 😏";
  ["f-lower", "f-upper", "f-num", "f-spec", "f-len"].forEach((i) => ($(i).textContent = 0));
  ["Weak", "Medium", "Strong"].forEach((l) => { $("p-" + l).style.width = "0"; $("v-" + l).textContent = "0%"; });
  document.querySelectorAll("#tips li").forEach((li) => li.classList.remove("ok"));
}

async function check() {
  const value = pw.value;
  if (!value) return reset();
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ password: value }),
    });
    const d = await res.json();
    if (!res.ok) return;
    const s = d.strength, f = d.features, cls = s.toLowerCase();

    $("result").hidden = false;
    $("badge").textContent = s;
    $("badge").className = "badge " + cls;
    $("conf").textContent = d.confidence + "%";
    $("fill").style.width = ({ Weak: 33, Medium: 66, Strong: 100 })[s] + "%";
    $("fill").style.background = COLORS[s];
    $("lock").className = "lock " + cls;
    $("msg").textContent = MESSAGES[s];

    $("f-lower").textContent = f.lowercase; $("f-upper").textContent = f.uppercase;
    $("f-num").textContent = f.numeric; $("f-spec").textContent = f.special; $("f-len").textContent = f.length;

    for (const l of ["Weak", "Medium", "Strong"]) {
      $("p-" + l).style.width = d.probabilities[l] + "%";
      $("v-" + l).textContent = d.probabilities[l] + "%";
    }
    const ok = { len: f.length >= 12, upper: f.uppercase > 0, lower: f.lowercase > 0, num: f.numeric > 0, spec: f.special > 0 };
    document.querySelectorAll("#tips li").forEach((li) => li.classList.toggle("ok", ok[li.dataset.k]));
  } catch (e) {
    $("msg").textContent = "Cannot reach the backend. Is app.py running?";
  }
}

pw.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(check, 150); });

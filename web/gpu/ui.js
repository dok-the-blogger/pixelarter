"use strict";

const $ = (id) => document.getElementById(id);
const data = JSON.parse($("data").textContent);
const { boards, calibrate, validateProfile, indexOffers, plan } = GPUPlanner;
const builtInCount = data.profiles.length;
const labels = { full: "Полный", partial: "Частичный", off: "Отключён" };
const switches = { full: true, partial: "partial", off: false };
const stock = { HIGH: "много", MEDIUM: "средне", LOW: "мало", NONE: "нет" };
const format = (x, n = 2) =>
    x.toLocaleString("ru-RU", { minimumFractionDigits: n, maximumFractionDigits: n });
const cents = (x) => Math.ceil((x - 1e-12) * 100) / 100;
const time = (s) => {
    const minutes = Math.ceil(s / 60);
    return `${Math.floor(minutes / 60)} ч ${String(minutes % 60).padStart(2, "0")} мин`;
};
const num = (id) => $(id).valueAsNumber;
const boardBy = (id) => boards.find((board) => board.id === id);
const nameOf = (p) =>
    p.name
        .toUpperCase()
        .replace(/^STAGE/, "Stage ")
        .replace("_V2", " v2");
const refBy = (p) => calibrate(p, data.profiles, data.history || []);
const current = () => data.profiles[Number($("profile").value)];
const numberKeys = [
    "epochs",
    "deadline",
    "budget",
    "fixedSeconds",
    "overhead",
    "disk",
    "fixedUSD",
    "extraGiB",
];
let catalog, stamp, selected;

function setPrices(offers, date) {
    catalog = indexOffers(offers);
    stamp = date
        ? new Date(date).toLocaleString("ru-RU", {
              timeZone: "Europe/Moscow",
              day: "numeric",
              month: "short",
              year: "numeric",
              hour: "2-digit",
              minute: "2-digit",
          }) + " МСК"
        : "";
    $("stamp").textContent = stamp || "Ручные цены";
    $("rates").replaceChildren();
    boards.forEach((b, i) => {
        const label = document.createElement("label");
        const input = document.createElement("input");
        const row = catalog.find((x) => x.id === b.id);
        label.textContent = b.name;
        input.type = "number";
        input.min = "0.001";
        input.step = "any";
        input.id = "price" + i;
        input.value = row?.rate ?? "";
        input.placeholder = "нет цены";
        label.append(input);
        $("rates").append(label);
    });
}

function loadProfile() {
    const p = current();
    const ref = refBy(p)[0];
    const base = { fixedSeconds: 0, overhead: 0, fixedUSD: 0, disk: 0, deadline: 24, budget: 30, ...ref };
    for (const k of numberKeys) {
        if (k === "extraGiB") continue;
        $(k).value = k === "epochs" ? p.epochs : base[k];
    }
    $("baseGpu").value = ref?.gpu || boards[2].id;
    $("baseMode").value = ref?.mode || p.defaultMode;
    $("epochSeconds").value = ref?.epochSeconds ?? "";
    $("evidence").textContent =
        ref?.note ||
        "Укажите длительность вычислений за одну эпоху и цены карт. Разовые расходы и дополнительные затраты времени по умолчанию равны нулю.";
    $("shape").textContent =
        `${p.channels} каналов × ${p.blocks} блоков   ·   ${p.input} → ${p.target} px   ·   BF16   ·   батч ${p.batch}   ·   ${format(p.samples, 0)} фрагментов за эпоху   ·   ${Math.ceil(p.samples / p.batch)} шагов`;
    if (ref?.transferredFrom)
        $("evidence").textContent =
            "Перенос с " +
            ref.transferredFrom +
            ". Прямых замеров нет. Параметры времени и бюджета также взяты из исходного профиля.";
    if (!ref || ref.transferredFrom || !catalog.length) $("settings").open = true;
    $("mode").value = "auto";
    selected = null;
    render();
}

function describe(r) {
    return (
        r.board.name +
        " · " +
        (r.mode === "off" ? "без пересчёта" : labels[r.mode].toLowerCase() + " пересчёт")
    );
}

function card(row, kind, label, info) {
    const head = `<div class="label ${kind === "known" ? "ok" : ""}">${label}</div>`;
    if (!row)
        return `<div class="card ${kind}">${head}<h3>Нет подходящего варианта</h3><p class="sub">${info}</p></div>`;
    return `<div class="card ${kind}">${head}<h3>${describe(row)}</h3>
    <div class="big">$${format(cents(row.cost))} &nbsp;<span>${time(row.seconds)}</span></div>
    <div class="faint">${info}</div></div>`;
}

function explain(r, result, settings, p) {
    const gaps = !r.fits ? "За пределами условий" : "В пределах условий";
    const support = r.board.supported
        ? "Карта есть в списке DOK"
        : "Для карты потребуется расширить список DOK";
    const source = r.measured
        ? "Скорость из истории"
        : r.manual
          ? "Скорость задана вручную"
          : "Скорость рассчитана по графу";
    const info = [
        ["Вычисления за эпоху", `${format(r.epoch, 1)} с`],
        [
            "Нужно для лимитов",
            r.maxStep > 0 ? `≤ ${format(Math.floor(r.maxStep * 1000) / 1000, 3)} с/шаг` : "Не уложиться",
        ],
        ["Тензоры + запас", `${format(r.saved, 1)} + ${format(settings.extraGiB, 1)} ГиБ`],
        ["На 1 000 фрагментов", `$${format(r.perThousand, 4)}`],
    ];
    const graph = p.modes[r.mode];
    $("detail").innerHTML =
        `<div class="action"><h3>${describe(r)}</h3><button id="save">Сохранить расчёт JSON</button></div>
    <p class="sub">${source} · ${gaps} · ${support} · Доступность на момент снимка — ${stock[r.board.availability] ?? "вручную"}</p>
    <div class="stats">${info.map(([title, value]) => `<div class="stat">${title}<strong>${value}</strong></div>`).join("")}</div>
    <p class="sub">GPU $${format((r.seconds * r.board.rate) / 3600)} · диск до $${format((r.seconds * settings.disk) / 3600)} · резерв $${format(settings.fixedUSD)}.
    Из ${time(r.seconds)} на подготовку, обслуживание и закрытие отведено ${time(result.other)}.
    ${format(graph.groups.reduce((total, g) => total + g[0], 0) / 1e12, 1)} трлн операций свёрток и матричных умножений за полный шаг.
    В секции <code>model</code> будущего YAML применимо <code>gradient_checkpointing: ${switches[r.mode]}</code>.</p>`;
    $("save").onclick = () => {
        const payload = {
            kind: "pixelarter-cost-estimate",
            launch: false,
            config_sha256: p.sha256,
            architecture: p.name,
            snapshot: $("stamp").textContent,
            options: settings,
            gpu: r.board.id,
            gradient_checkpointing: switches[r.mode],
            gpu_usd_hour: r.board.rate,
            projected_seconds: r.seconds,
            planned_usd: cents(r.cost),
            timing: source,
            anchor_gpu: result.base.gpu,
            anchor_mode: result.base.mode,
            source_config_sha256: result.base.sourceSha256 || p.sha256,
            anchor_epoch_seconds: result.base.epochSeconds,
            fits: r.fits,
            reasons: r.reasons,
            controller_gpu_supported: r.board.supported,
            memory_allowance_gib: r.needed,
        };
        const a = document.createElement("a");
        a.href = URL.createObjectURL(
            new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" }),
        );
        a.download = "Pixelarter-GPU-plan.json";
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    };
}

function referenceData(p) {
    const history = refBy(p);
    const base = history[0];
    const gpu = $("baseGpu").value;
    const mode = $("baseMode").value;
    const epochSeconds = num("epochSeconds");
    if (base && base.gpu === gpu && base.mode === mode && base.epochSeconds === epochSeconds) return history;
    if (!(epochSeconds > 0)) throw new Error("Задайте базовое время эпохи в параметрах расчёта.");
    return [{ sha256: p.sha256, gpu, mode, epochSeconds, manual: true }];
}

function prices() {
    const offers = [];
    let custom = false;
    boards.forEach((b, i) => {
        const field = $("price" + i);
        const row = catalog.find((x) => x.id === b.id);
        const rate = field.valueAsNumber;
        if (!field.checkValidity()) throw new Error("Проверьте тариф " + b.name);
        if (!field.value) {
            if (row) custom = true;
            return;
        }
        if (rate !== row?.rate) custom = true;
        offers.push({ ...b, rate, availability: row?.availability || "MANUAL" });
    });
    $("stamp").textContent = custom ? "Цены изменены вручную" : stamp || "Ручные цены";
    if (!offers.length) throw new Error("Введите хотя бы один почасовой тариф в параметрах расчёта.");
    return offers;
}

function display() {
    const p = current();
    const opts = {
        goal: $("goal").value,
        mode: $("mode").value,
        supportedOnly: $("supportedOnly").checked,
        slowdown: Number($("slowdown").value),
    };
    for (const k of numberKeys) {
        if (!$(k).checkValidity())
            throw new Error("Проверьте поле «" + $(k).parentElement.textContent.trim() + "».");
        opts[k] = num(k);
    }
    const result = plan(p, prices(), referenceData(p), opts);
    const { base, measured, choice } = result;
    const winner = choice?.measured ? result.rows.find((r) => r.fits && !r.measured) : choice;
    const knownText = base.transferredFrom
        ? "Все варианты рассчитаны по профилю " +
          base.transferredFrom +
          ". Прямых замеров новой архитектуры пока нет."
        : measured
          ? `Темп обучения из истории${base.observed ? " (" + base.observed + " эпох)" : ""}. Сумма и срок — прогноз на весь запуск.`
          : "В заданных пределах нет конфигурации с измеренным темпом. Условия исключения видны в таблице.";
    const otherText = winner
        ? (winner.board.supported ? "Карта поддерживается DOK." : "Карта вне списка DOK.") +
          (winner.manual ? " Скорость введена вручную." : " Скорость этой конфигурации не измерена.")
        : "Попробуйте увеличить срок или бюджет либо снять фильтр карт DOK.";
    $("summary").innerHTML =
        card(measured, "known", "По истории запусков", "") +
        card(
            winner,
            "calc",
            choice?.measured
                ? "Другой сценарий"
                : opts.goal === "speed"
                  ? "По расчёту · минимум времени"
                  : "По расчёту · минимум затрат",
            otherText,
        );
    $("summary").querySelector(".known p, .known .faint").textContent = knownText;
    const keys = new Set();
    const shown = result.rows.filter((r) => {
        if ($("fitsOnly").checked && !r.fits) return false;
        if (opts.supportedOnly && !r.board.supported) return false;
        if (!$("allModes").checked && keys.has(r.board.id) && !r.measured && !r.manual) return false;
        keys.add(r.board.id);
        return true;
    });
    const key = (r) => r.board.id + "/" + r.mode;
    const picked = shown.find((r) => key(r) === selected) || shown[0];
    $("rows").innerHTML =
        shown
            .map((r, i) => {
                const status = r.reasons.length
                    ? r.reasons.join(" · ")
                    : r.measured
                      ? "Из истории"
                      : r.manual
                        ? "Вручную"
                        : r.board.supported
                          ? "Прогноз"
                          : "Прогноз · вне DOK";
                return `<tr data-row="${i}" class="${r.fits ? "" : "excluded"} ${r === picked ? "chosen" : ""}">
      <td><button aria-pressed="${r === picked}">${r.board.name}<span class="faint">${r.board.vram}</span></button></td>
      <td>${labels[r.mode]}</td><td>${format(r.board.rate)}</td><td>${time(r.seconds)}</td>
      <td><b>${format(cents(r.cost))}</b></td><td>${format(r.step, 3)}</td>
      <td>${r.cutoff > 0 ? format(r.cutoff, 3) : "—"}</td>
      <td class="${r.measured ? "ok" : "accent"}">${status}</td></tr>`;
            })
            .join("") ||
        '<tr><td colspan="8">Нет подходящих карт. Измените ограничения или фильтры.</td></tr>';
    $("rows").onclick = (e) => {
        const tr = e.target.closest("tr[data-row]");
        if (!tr) return;
        const row = shown[Number(tr.dataset.row)];
        selected = key(row);
        for (const el of $("rows").querySelectorAll("[data-row]")) {
            el.classList.toggle("chosen", el === tr);
            el.querySelector("button").setAttribute("aria-pressed", String(el === tr));
        }
        explain(row, result, opts, p);
    };
    $("caption").textContent =
        result.baseCost === null
            ? "¹ Для порога нужна цена базовой карты. Выберите строку для подробностей."
            : "¹ Чтобы сэкономить относительно " +
              boardBy(base.gpu).name +
              " (" +
              labels[base.mode].toLowerCase() +
              "), нужен шаг короче порога в секундах. " +
              ($("allModes").checked
                  ? ""
                  : "Показан лучший режим каждой карты и базовый замер при наличии. ") +
              "Выберите строку для подробностей.";
    $("detail").hidden = !picked;
    if (picked) explain(picked, result, opts, p);
}

function render() {
    try {
        display();
        $("results").hidden = false;
        $("error").hidden = true;
    } catch (err) {
        $("results").hidden = true;
        $("error").textContent = err.message;
        $("error").hidden = false;
    }
}

function reset() {
    data.profiles.length = builtInCount;
    $("profile").options.length = builtInCount;
    $("newProfile").value = "";
    $("profile").value = "0";
    $("baseGpu").value = boards[2].id;
    $("goal").value = "cost";
    $("slowdown").value = "0";
    $("extraGiB").value = "10";
    for (const k of ["supportedOnly", "allModes", "fitsOnly"]) $(k).checked = false;
    $("quotes").value = "";
    $("settings").open = false;
    setPrices(data.offers || [], data.asOf);
    loadProfile();
}

data.profiles.forEach((p, i) => $("profile").append(new Option(nameOf(p), String(i))));
boards.forEach((b) => $("baseGpu").append(new Option(b.name, b.id)));
$("reset").onclick = reset;
document.addEventListener("input", (e) => {
    if (e.target.id === "profile") {
        loadProfile();
        return;
    }
    if (e.target.type === "file") return;
    selected = null;
    render();
});
$("newProfile").onchange = async () => {
    const file = $("newProfile").files[0];
    if (!file) return;
    try {
        if (file.size > 2000000) throw new Error("Слишком большой файл");
        const payload = JSON.parse(await file.text());
        if (!Array.isArray(payload.profiles) || !payload.profiles.length) throw new Error("Нет профилей");
        const parsed = payload.profiles.map(validateProfile);
        for (const p of parsed) {
            if (data.profiles.some((other) => other.sha256 === p.sha256)) continue;
            $("profile").append(new Option(nameOf(p), String(data.profiles.length)));
            data.profiles.push(p);
        }
        $("profile").value = String(data.profiles.findIndex((p) => p.sha256 === parsed[0].sha256));
        loadProfile();
    } catch (err) {
        $("error").textContent = "Профили не изменились. " + err.message;
        $("error").hidden = false;
    }
};
$("quotes").onchange = async () => {
    const file = $("quotes").files[0];
    if (!file) return;
    try {
        if (file.size > 2000000) throw new Error("Слишком большой файл");
        const snapshot = JSON.parse(await file.text());
        if (
            snapshot.cloud !== "SECURE" ||
            snapshot.provider !== "runpod" ||
            snapshot.product !== "POD" ||
            !Array.isArray(snapshot.offers) ||
            !Number.isFinite(Date.parse(snapshot.as_of)) ||
            !indexOffers(snapshot.offers).length
        ) {
            throw new Error("Ожидается снимок RunPod Secure для Pod");
        }
        setPrices(snapshot.offers, snapshot.as_of);
        render();
    } catch (err) {
        $("error").textContent = "Цены не изменились. " + err.message;
        $("error").hidden = false;
    }
};
const docs = [
    [
        "GeForce",
        "https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf",
    ],
    [
        "RTX PRO",
        "https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1.0.pdf",
    ],
    ["RTX PRO Server", "https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/"],
    ["A40", "https://images.nvidia.com/content/Solutions/data-center/a40/nvidia-a40-datasheet.pdf"],
    ["L40S", "https://www.nvidia.com/en-us/data-center/l40s/"],
    ["A100", "https://www.nvidia.com/en-us/data-center/a100/"],
    ["H100", "https://www.nvidia.com/en-us/data-center/h100/"],
    ["H100 PCIe", "https://resources.nvidia.com/en-us-hopper-architecture"],
    ["H200", "https://www.nvidia.com/en-us/data-center/h200/"],
];
$("sources").innerHTML =
    "Характеристики NVIDIA · " +
    docs
        .map(([name, url]) => `<a target="_blank" rel="noopener noreferrer" href="${url}">${name}</a>`)
        .join(" ");
reset();

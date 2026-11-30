function localizeRecordedTimes(root) {
    const twoDigits = (number) => String(number).padStart(2, "0");
    for (const time of root.querySelectorAll("time.recorded-time")) {
        const utc = time.dateTime;
        // Parse to whole seconds so the stored subsecond precision survives
        // the conversion without relying on Date's millisecond resolution.
        const local = new Date(`${utc.slice(0, 19)}Z`);
        if (Number.isNaN(local.getTime())) continue;

        const clock = [local.getHours(), local.getMinutes(), local.getSeconds()].map(twoDigits).join(":");
        const date = [local.getFullYear(), twoDigits(local.getMonth() + 1), twoDigits(local.getDate())].join("-");
        const offset = -local.getTimezoneOffset();
        const magnitude = Math.abs(offset);
        const zone = offset === 0
            ? "UTC"
            : `${offset < 0 ? "-" : "+"}${twoDigits(Math.floor(magnitude / 60))}:${twoDigits(magnitude % 60)}`;
        const compact = time.hasAttribute("data-compact");
        time.firstElementChild.textContent = compact ? clock : clock + utc.slice(19, -1);
        time.lastElementChild.textContent = compact ? date : `${date} ${zone}`;
        time.title = `${date} ${clock}${utc.slice(19, -1)} ${zone}`;
    }
}

localizeRecordedTimes(document);

import { test } from "node:test";
import assert from "node:assert/strict";
import { localize, setLang } from "../src/i18n.ts";

const data = () => ({ en: { "Có ECC.": "With ECC." },
  hardware: [{ name: "Có ECC.", fields: { ecc: { value: true, note: "Có ECC." }, bus: { note: "Chưa dịch." } } }], tag: "constructor" });

test("localize swaps the data's Vietnamese text for its English on English pages only", () => {
  setLang("vi");
  assert.equal(localize(data()).hardware[0].fields.ecc.note, "Có ECC.");
  setLang("en");
  const d = localize(data());
  assert.equal(d.hardware[0].fields.ecc.note, "With ECC.");
  assert.equal(d.hardware[0].name, "With ECC."); // any string with an entry, not only notes
  assert.equal(d.hardware[0].fields.bus.note, "Chưa dịch."); // no entry: left as it is
  assert.equal(d.en["Có ECC."], "With ECC."); // the table itself is not rewritten
  assert.equal(d.tag, "constructor"); // only the table's own entries, not Object.prototype
  setLang("vi");
});

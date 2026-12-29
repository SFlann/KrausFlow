// Only load the TeX packages used in the docs. Never execute document HTML.
import { readFileSync } from "node:fs";
import { mathjax } from "@mathjax/src/js/mathjax.js";
import { TeX } from "@mathjax/src/js/input/tex.js";
import { SVG } from "@mathjax/src/js/output/svg.js";
import { liteAdaptor } from "@mathjax/src/js/adaptors/liteAdaptor.js";
import { RegisterHTMLHandler } from "@mathjax/src/js/handlers/html.js";
import "@mathjax/src/js/input/tex/ams/AmsConfiguration.js";
import "@mathjax/src/js/util/asyncLoad/esm.js";

const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const page = mathjax.document("", {
  InputJax: new TeX({
    packages: ["base", "ams"],
    formatError: (_, error) => { throw error; },
  }),
  OutputJax: new SVG({ fontCache: "none" }),
});

for (const { file, line, math, display } of JSON.parse(readFileSync(0, "utf8"))) {
  try {
    const node = await page.convertPromise(math, { display });
    const svg = adaptor.outerHTML(node);
    if (!svg.includes("<svg") || /data-mjx-error|data-mml-node="merror"/.test(svg)) {
      throw new Error("MathJax did not produce a valid equation");
    }
  } catch (error) {
    console.error(`${file}:${line}: ${error.message} in ${math}`);
    process.exitCode = 1;
  }
}

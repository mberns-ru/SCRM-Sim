# Vendored files for the network map

Saved locally so the map in `network_view.py` works without internet. `network_view._map_js()`
bundles them with `assets/network_map.js` into the component's JavaScript.

| File | Package | Source | License |
|---|---|---|---|
| `d3.min.js` | d3 7.9.0 | https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js | ISC (`LICENSE-d3.txt`) |
| `topojson-client.min.js` | topojson-client 3.1.0 | https://cdn.jsdelivr.net/npm/topojson-client@3.1.0/dist/topojson-client.min.js | ISC (`LICENSE-topojson-client.txt`) |
| `countries-110m.json` | world-atlas 2.0.2 (Natural Earth 1:110m countries, public domain) | https://cdn.jsdelivr.net/npm/world-atlas@2.0.2/countries-110m.json | ISC (`LICENSE-world-atlas.txt`) |

Downloaded 2026-12-04. To update, download the new versions to the same file names.

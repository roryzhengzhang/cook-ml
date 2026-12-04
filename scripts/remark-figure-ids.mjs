import { slug } from 'github-slugger';
import { toString } from 'mdast-util-to-string';
import { visit } from 'unist-util-visit';

// Give every image and table a stable id so prose can link to it, as in
// [the figure](#fig-next-token-chain) or [the table](#table-part-value).
//
// Figures take their image file name without the chapter prefix ("15a-") or extension.
// Tables take the slug of their first two header cells. A repeat on the same page
// gets "-2", "-3" and so on.
export function figureId(src) {
  const name = src.split(/[?#]/)[0].split('/').pop().replace(/\.[a-z0-9]+$/i, '');
  return `fig-${slug(name.replace(/^\d+[a-z]?-/i, ''))}`;
}

export function tableId(table) {
  const header = table.children[0]?.children ?? [];
  const words = header.slice(0, 2).map((cell) => slug(toString(cell))).filter(Boolean);
  return `table-${words.join('-').replace(/-+/g, '-').replace(/^-|-$/g, '') || 'data'}`;
}

export default function remarkFigureIds() {
  return (tree) => {
    const seen = new Map();
    const unique = (id) => {
      const count = (seen.get(id) ?? 0) + 1;
      seen.set(id, count);
      return count === 1 ? id : `${id}-${count}`;
    };
    visit(tree, (node) => {
      let id;
      if (node.type === 'image' && node.url) id = figureId(node.url);
      else if (node.type === 'table') id = tableId(node);
      else return;
      node.data ??= {};
      node.data.hProperties = { ...node.data.hProperties, id: unique(id) };
    });
  };
}

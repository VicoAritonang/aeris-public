/** Plotly styling that follows the UI theme (fonts and ink from the design tokens, transparent paper). */
export function plotTheme(size = 11) {
  const dark = typeof document !== 'undefined' && document.documentElement.classList.contains('dark')
  return {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: { size, family: 'Mona Sans Variable, ui-sans-serif, system-ui, sans-serif', color: dark ? '#c4c8cf' : '#3b414b' },
    hoverlabel: { font: { family: 'JetBrains Mono Variable, monospace', size: 11 } },
  }
}

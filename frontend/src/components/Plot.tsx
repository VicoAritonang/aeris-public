import { lazy, Suspense, type ComponentProps } from 'react'
import type PlotType from 'react-plotly.js'
import { Spinner } from './ui'

/** Plotly is ~4 MB: load it on demand in its own chunk. */
const LazyPlot = lazy(async () => {
  const [{ default: Plotly }, { default: factory }] = await Promise.all([import('plotly.js-dist-min'), import('react-plotly.js/factory')])
  return { default: factory(Plotly) }
})

export function Plot(props: ComponentProps<typeof PlotType>) {
  return (
    <Suspense fallback={<Spinner label="Loading chart…" />}>
      <LazyPlot {...props} />
    </Suspense>
  )
}

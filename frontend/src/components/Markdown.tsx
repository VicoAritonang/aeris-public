import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { reportUrl } from '@/lib/report'

export function Markdown({ children }: { children: string }) {
  return (
    <div className="prose-report text-sm leading-relaxed">
      <ReactMarkdown remarkPlugins={[remarkGfm]} urlTransform={reportUrl}
        components={{ img: ({ src, alt }) => (src ? <img src={String(src)} alt={alt ?? ''} loading="lazy" className="my-3 max-h-[420px] rounded-lg border border-border bg-white" /> : null) }}>
        {children}
      </ReactMarkdown>
    </div>
  )
}

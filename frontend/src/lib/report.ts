import { defaultUrlTransform } from 'react-markdown'

/** Reports embed plots by local file path (…/plots/<artifact id>.png); serve them through the artifact API instead. */
export function reportUrl(url: string): string {
  const m = /[\\/]plots[\\/]([a-z]+_[0-9a-z]+)\.png$/i.exec(url)
  return m ? `/api/artifacts/${m[1]}` : defaultUrlTransform(url)
}

export const lessons = Object.values(import.meta.glob('./content/*.md',{eager:true})).map(m=>({...m.frontmatter,Content:m.Content})).sort((a,b)=>b.slug.localeCompare(a.slug))

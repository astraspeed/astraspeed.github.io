import {chromium} from 'playwright-core'
import assert from 'node:assert/strict'
const b=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',chromiumSandbox:true})
try{
 const p=await b.newPage()
 p.setDefaultTimeout(3500)
 await p.route('https://www.youtube-nocookie.com/**',r=>r.abort())
 const url=process.env.SITE||'http://127.0.0.1:4173'
 for(const width of [1440,375]){
  await p.setViewportSize({width,height:900})
  await p.goto(url)
  await p.locator('#slider').press('End')
  assert.match(await p.innerText('output'),/8, 9\]$/)
  await p.fill('[type=search]','gpu')
  assert.equal(await p.locator('.card:visible').count(),1)
  await p.fill('[type=search]','')
  await p.locator('#slider').press('Home')
  if(!process.env.SITE)await p.screenshot({path:'/tmp/astra-'+width+'.png'})
  for(const kind of ['merge','gpu']){
   await p.goto(url+'/lessons/'+kind+'/')
   assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth),width)
   while(await p.isEnabled('#next'))await p.click('#next')
   assert.equal(await p.innerText('output'),kind==='gpu'?'Result · 4 ms':'Result · [[1,7],[8,9]]')
   await p.fill('#ranges','[[8,1]]');await p.click('#run')
   assert.match(await p.innerText('#trace'),/Check/)
   await p.fill('#ranges','[]');await p.click('#run')
   while(await p.isEnabled('#next'))await p.click('#next')
   assert.equal(await p.innerText('output'),kind==='gpu'?'Result · 0 ms':'Result · []')
   await p.click('#reset')
  }
  console.log(width,'passed')
 }
}finally{await b.close()}

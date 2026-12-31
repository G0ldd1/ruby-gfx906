'use strict';
// The console in other languages, without touching its text: every phrase shown is looked up in the
// language's file (lang-fr.js…). A phrase that is not there stays in English. The language is the
// browser's; the menu next to Refresh changes it, and the choice is kept only while it differs.
const lang=(()=>{
 const known={en:{name:'English',flag:'🇬🇧',locale:'en-US',words:{},patterns:[]}};
 const codes=['en','fr','es','it','de','el'];
 // never translated: what the model and the person write, code, file and model names
 const keep='#reply,.turn>div,pre,code,textarea,script,style,#lang,[data-keep]';
 const attrs=['placeholder','aria-label','title','data-label'];
 const source=new WeakMap(),shown=new WeakMap(),missing=new Set();
 let now=known.en;

 function word(text){return now.words[text]??text}
 function translate(text){
  const core=text.trim().replace(/\s+/g,' ');
  if(now===known.en||!/[A-Za-z]/.test(core))return text;
  let out=now.words[core];
  if(out===undefined)for(const [pattern,to] of now.patterns){
   const m=pattern.exec(core);
   if(m){out=typeof to==='function'?to(m,word):core.replace(pattern,to);break}
  }
  if(out===undefined){if(/[a-z]{3}/.test(core))missing.add(core);return text}
  return text.slice(0,text.length-text.trimStart().length)+out+text.slice(text.trimEnd().length);
 }
 // The English text of a node is remembered, so that another language starts from it again.
 function text(node){
  if(node.parentElement?.closest(keep))return;
  if(node.data!==shown.get(node))source.set(node,node.data);
  const out=translate(source.get(node));
  shown.set(node,out);
  if(out!==node.data)node.data=out;
 }
 function attributes(el){
  let mine=source.get(el);
  for(const name of attrs){
   const value=el.getAttribute(name);
   if(value===null)continue;
   if(!mine)source.set(el,mine={});
   if(value!==mine[name]?.[1])mine[name]=[value];
   mine[name][1]=translate(mine[name][0]);
   if(mine[name][1]!==value)el.setAttribute(name,mine[name][1]);
  }
 }
 function walk(node){
  if(node.nodeType===3)return text(node);
  if(node.nodeType!==1||node.closest(keep))return;
  attributes(node);
  for(const el of node.querySelectorAll('[placeholder],[aria-label],[title],[data-label]'))if(el.matches('textarea')||!el.closest(keep))attributes(el);
  const texts=document.createTreeWalker(node,NodeFilter.SHOW_TEXT);
  while(texts.nextNode())text(texts.currentNode);
 }

 function preferred(){
  for(const tag of navigator.languages||[navigator.language||'en']){
   const code=String(tag).slice(0,2).toLowerCase();
   if(codes.includes(code))return code;
  }
  return 'en';
 }
 function stored(code){
  try{
   if(code===preferred())localStorage.removeItem('lang');else if(code)localStorage.setItem('lang',code);
   const kept=localStorage.getItem('lang');
   return codes.includes(kept)?kept:null;
  }catch{return code&&code!==preferred()?code:null}
 }
 function load(code){
  if(known[code])return Promise.resolve();
  return new Promise(done=>{
   const script=document.createElement('script');
   script.src='/lang-'+code+'.js';script.onload=script.onerror=done;
   document.head.append(script);
  });
 }
 async function use(code){
  const kept=stored(code)||preferred();
  await load(kept);
  now=known[kept]||known.en;
  document.documentElement.lang=now===known.en?'en':kept;
  const menu=document.querySelector('#lang');
  if(menu)menu.value=document.documentElement.lang;
  missing.clear();
  walk(document.documentElement);
 }

 const menu=document.querySelector('#lang');
 if(menu){
  const short={en:'🇬🇧 EN',fr:'🇫🇷 FR',es:'🇪🇸 ES',it:'🇮🇹 IT',de:'🇩🇪 DE',el:'🇬🇷 EL'};
  for(const code of codes)menu.add(new Option(short[code],code));
  menu.onchange=()=>use(menu.value);
 }
 new MutationObserver(list=>{for(const m of list){
  if(m.type==='childList')m.addedNodes.forEach(walk);
  else if(m.type==='characterData')text(m.target);
  else if(m.target.matches('textarea')||!m.target.closest(keep))attributes(m.target);
 }}).observe(document.documentElement,{childList:true,subtree:true,characterData:true,attributes:true,attributeFilter:attrs});
 use();
 return {add(code,entry){known[code]=entry},use,translate,missing,get locale(){return now.locale}};
})();

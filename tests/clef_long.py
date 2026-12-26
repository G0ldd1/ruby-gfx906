import sys,json,subprocess
short=dict(model="clef-2",state={"item":"banana","quantity":2},questions={
 "edible":{"type":"noul","instructions":"Is the item a fruit?"},
 "count":{"type":"choice","instructions":"How many items?","criteria":{"two":"2","one":"1"}},
 "amount":{"type":"score","instructions":"Select the quantity.","criteria":["none","one","two"]}})
requests=[short]
for n in (8192,32768):
 requests.extend([dict(short,state="Item banana, quantity two. "*8500,max_length=n),short])
data=''.join(json.dumps(x)+'\n' for x in requests)
p=subprocess.run([sys.argv[1],"--clef",sys.argv[2],"--stdin","--ctx","32768"],text=True,input=data,stdout=subprocess.PIPE,check=True)
rows=[json.loads(x) for x in p.stdout.splitlines() if x.startswith('{')]
for x in rows: print(json.dumps(x))
assert len(rows)==5 and rows[0]==rows[2]==rows[4]
for i,n in [(1,8192),(3,32768)]:
 assert rows[i]['usage']['input_tokens']==n and rows[i]['usage']['truncated']
 assert rows[i]['answers']['edible']['noul']>0.5 and rows[i]['answers']['count']['choice']=='two'
print("PASS Clef 8K / 32K decisions and reset")

import base64, json, sys, subprocess
def media(color,video):
    args=["ffmpeg","-v","error","-f","lavfi","-i",f"color=c={color}:s=336x336:d=2:r=4","-threads","1"]
    args+=(["-c:v","mpeg4","-movflags","frag_keyframe+empty_moov","-f","mp4"] if video else ["-frames:v","1","-c:v","png","-f","image2pipe"])
    return base64.b64encode(subprocess.check_output(args+["pipe:1"])).decode()
r=dict(model="clef-2",state="Classify the color.",questions={"color":{"type":"choice","instructions":"Which color covers the whole image or video?", "criteria":{"red":"red","blue":"blue"}}})
requests=[]
for video in (False,True):
 for color in ("red","blue"):
    requests.append(dict(r,**{"videos" if video else "images":[media(color,video)]}))
requests.append(requests[0])
p=subprocess.run([sys.argv[1],"--clef",sys.argv[2],"--ctx","4096","--mmproj",sys.argv[3],"--stdin"],
    input="".join(json.dumps(req)+"\n" for req in requests),text=True,stdout=subprocess.PIPE,check=True)
rows=[json.loads(s) for s in p.stdout.splitlines() if s.startswith("{")]
for row in rows:print(json.dumps(row))
assert [row["answers"]["color"]["choice"] for row in rows]==["red","blue","red","blue","red"]
assert rows[0]==rows[-1]
print("PASS Clef color images, videos and repeatability")

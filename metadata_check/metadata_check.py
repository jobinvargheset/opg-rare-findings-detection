"""Do file names, size, checksum or embedded (EXIF) metadata of the original radiographs reveal the 16 repeated patients? Read-only on the images."""
import glob,os,re,json,hashlib,collections,itertools
from PIL import Image,ExifTags
H=os.path.dirname(os.path.abspath(__file__)); U=glob.glob(H+"/../dataset/unpacked/*/Dental OPG (Object Detection)")[0]
F={os.path.splitext(os.path.basename(p))[0]:p for p in glob.glob(U+"/Original Dataset/*") if p.lower().endswith((".jpg",".jpeg",".png"))}
R={}
for k,p in F.items():
    im=Image.open(p); e=im.getexif(); d={ExifTags.TAGS.get(t,str(t)):str(v)[:60] for t,v in e.items()}
    try: d.update({ExifTags.TAGS.get(t,str(t)):str(v)[:60] for t,v in e.get_ifd(0x8769).items()})
    except Exception: pass
    R[k]=dict(size=im.size,md5=hashlib.md5(open(p,"rb").read()).hexdigest(),exif=d,info=sorted(x for x in im.info if x!="exif"),bytes=os.path.getsize(p))
G=json.load(open(H+"/groups.json"))
print("images",len(R),"| with any EXIF",sum(bool(r["exif"]) for r in R.values()),"| tags",collections.Counter(t for r in R.values() for t in r["exif"]).most_common(25))
print("sizes",len({r["size"] for r in R.values()}),"| identical files",len(R)-len({r["md5"] for r in R.values()}),"| info",collections.Counter(tuple(r["info"]) for r in R.values()).most_common(4))
for g in G: print(g,[(R[x]["size"],{t:v for t,v in R[x]["exif"].items() if "Date" in t or t in("Model","Make","Software","ImageUniqueID")}) for x in g if x in R])
json.dump(R,open(H+"/metadata.json","w"),indent=0)

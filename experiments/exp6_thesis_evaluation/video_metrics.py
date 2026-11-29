"""Project tracking and warning metric functions from compare_vehicle_clips.py."""
import xml.etree.ElementTree as ET
import zipfile

import cv2
import motmetrics as mm
import numpy as np

NAMES = ["person", "two_wheeler", "vehicle"]
NATIVE = ["person", "two_wheeler", "large_vehicle", "car", "train"]

def overlaps(a,bs):
    a=np.asarray(a);bs=np.asarray(bs).reshape(-1,4)
    inter=np.maximum(0,np.minimum(a[2:],bs[:,2:])-np.maximum(a[:2],bs[:,:2])).prod(1)
    return inter/np.maximum(1e-9,(a[2:]-a[:2]).prod()+(bs[:,2:]-bs[:,:2]).prod(1)-inter)

def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.integer):return int(x)
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    return x

def group(c):return 2 if c in (2,3) else c

def read_gt(path,frames):
    with zipfile.ZipFile(path) as z:
        xml=z.read(next(n for n in z.namelist() if n.endswith('.xml')))
    root=ET.fromstring(xml);result=[[] for _ in range(frames)]
    for tr in root.findall('track'):
        c=NATIVE.index(tr.attrib['label']);tid=int(tr.attrib['id'])
        for b in tr.findall('box'):
            f=int(b.attrib['frame'])
            if f>=frames or b.attrib.get('outside','0')=='1':continue
            box=[float(b.attrib[k]) for k in ('xtl','ytl','xbr','ybr')]
            result[f].append(dict(cls=c,track_id=tid,xyxy=box,occluded=b.attrib.get('occluded')=='1'))
    for row in result:assert len({g['track_id'] for g in row})==len(row)
    return result

def in_roi(box,clip):
    xy=box['xyxy'];x1,y1,x2,y2=map(int,xy)
    pts=np.array([[int(x*clip['width']),int(y*clip['height'])] for x,y in clip['roi']],np.int32)
    return cv2.pointPolygonTest(pts,((x1+x2)/2.0,float(y2)),False)>=0

def gt_tracks(clip,fi):
    return [dict(xyxy=g['xyxy'],track_id=g['track_id'],confidence=1.,group_id=group(g['cls']),name=NAMES[group(g['cls'])]) for g in clip['gt'][fi] if g['cls']<4]

def tracking_acc(clip,rows,scope,stride,selected_group=None):
    acc=mm.MOTAccumulator(auto_id=False)
    for row in rows:
        fi=row['frame'];gs=gt_tracks(clip,fi);ps=[dict(p,group_id=group(p['group_id'])) for p in row['tracks'] if p['group_id']<4]
        if scope=='roi_buffer':gs=[p for p in gs if in_roi(p,clip)];ps=[p for p in ps if in_roi(p,clip)]
        if selected_group is not None:gs=[p for p in gs if p['group_id']==selected_group];ps=[p for p in ps if p['group_id']==selected_group]
        matrix=np.full((len(gs),len(ps)),np.nan)
        for i,g in enumerate(gs):
            ious=overlaps(g['xyxy'],[p['xyxy'] for p in ps])
            for j,p in enumerate(ps):
                if p['group_id']==g['group_id'] and ious[j]>=.5:matrix[i,j]=1-ious[j]
        acc.update([p['track_id'] for p in gs],[p['track_id'] for p in ps],matrix,frameid=fi)
    return acc

def track_metrics(clips,replays,scope,stride,selected_group=None):
    accs=[tracking_acc(c,replays[c['name']],scope,stride,selected_group) for c in clips]
    keys=['idf1','idp','idr','num_switches','num_fragmentations','num_misses','num_false_positives','num_detections','num_objects','precision','recall']
    summary=mm.metrics.create().compute_many(accs,names=[c['name'] for c in clips],metrics=keys,generate_overall=True)
    return clean(summary.to_dict(orient='index'))

def bool_counts(actual,pred):
    tp=sum(a and p for a,p in zip(actual,pred));fp=sum(not a and p for a,p in zip(actual,pred));fn=sum(a and not p for a,p in zip(actual,pred));tn=len(actual)-tp-fp-fn
    return dict(tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn),precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None)

def intervals(rows,fps,mode):
    active={};events=[]
    for row in rows:
        now={o['id'] for o in row['warnings'][mode]['objects'] if o['violating']}
        for tid in now:
            if tid not in active:active[tid]=dict(track_id=tid,start_frame=row['frame'],end_frame=row['frame'])
            active[tid]['end_frame']=row['frame']
        for tid in list(active):
            if tid not in now:events.append(active.pop(tid))
    events.extend(active.values())
    return [dict(e,start_seconds=e['start_frame']/fps,end_seconds=e['end_frame']/fps) for e in events]

def alarm_metrics(clip,pred,reference):
    result={}
    for mode in ('train_approaching','no_train'):
        actual=[r['warnings'][mode]['alarm'] for r in reference];model=[r['warnings'][mode]['alarm'] for r in pred]
        result[mode]=dict(frame_counts=bool_counts(actual,model),reference_warning_intervals=intervals(reference,clip['fps'],mode),predicted_warning_intervals=intervals(pred,clip['fps'],mode),
                          reference_kind='GT-derived conditional warning; not independent manual event labels')
    return result

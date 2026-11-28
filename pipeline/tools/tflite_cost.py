"""Ước lượng MAC và RAM tensor đỉnh của file .tflite (RAM chưa gồm phần phụ của TFLite Micro).
  python pipeline/tools/tflite_cost.py a.tflite b.tflite
"""
import sys, os
import tensorflow as tf
def an(f):
    it=tf.lite.Interpreter(model_path=f,experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    T={t['index']:t for t in it.get_tensor_details()}
    ops=it._get_ops_details();mac={};last={};first={}
    inp=[i['index'] for i in it.get_input_details()]
    for i in inp:first[i]=-1
    outs=[o['index'] for o in it.get_output_details()]
    for k,o in enumerate(ops):
        n=o['op_name']
        out=T[o['outputs'][0]]['shape']
        if n=='CONV_2D': w=T[o['inputs'][1]]['shape'];m=int(out[1]*out[2]*w[0]*w[1]*w[2]*w[3])
        elif n=='DEPTHWISE_CONV_2D': w=T[o['inputs'][1]]['shape'];m=int(out[1]*out[2]*w[1]*w[2]*w[3])
        else:m=0
        mac.setdefault(n,[0,0]);mac[n][0]+=1;mac[n][1]+=m
        for j in o['outputs']:first[j]=k
        for j in o['inputs']:
            if j in first:last[j]=k
    for j in outs:last[j]=len(ops)
    peak=0
    for k in range(len(ops)):
        s=sum(int(T[j]['shape'].prod()) for j in first if first[j]<=k<=last.get(j,first[j]))
        peak=max(peak,s)
    print(f,it.get_input_details()[0]['shape'],'MAC %.0fM'%(sum(v[1] for v in mac.values())/1e6),{k:(v[0],round(v[1]/1e6)) for k,v in mac.items()},'peak tensors KB',peak//1024,'file KB',os.path.getsize(f)//1024)
for f in sys.argv[1:]:
    an(f)

"""YuNet is published with a fixed 640x640 input. Free the picture size so small pictures cost less."""
import sys,onnx
m=onnx.load(sys.argv[1])
for t in list(m.graph.input)+list(m.graph.output):
    for i,d in enumerate(t.type.tensor_type.shape.dim):
        if i>0 and not (t.name=='input' and i==1): d.dim_param='%s_%d'%(t.name,i)
del m.graph.value_info[:]
onnx.save(m,sys.argv[2])

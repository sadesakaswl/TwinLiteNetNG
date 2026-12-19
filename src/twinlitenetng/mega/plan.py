"""Lower Nano Wide-8 into a static NHWC instruction stream, without changing its weights."""
from collections import Counter
from dataclasses import dataclass
from math import prod

from torch import nn
from twinlitenetng.training import split_parameters


@dataclass(frozen=True)
class T:
    offset: int
    shape: tuple

    def view(self, *shape):
        assert prod(shape) == prod(self.shape)
        return T(self.offset, shape)


class Plan:
    def __init__(self, net, batch, h=384, w=640, *, compact=False, fused=True, advanced=False):
        assert (h, w) == (384,640) and batch > 0
        assert len(net.encoder.level2) == len(net.encoder.level3) == 1
        assert net.caam.bin_size == (2,4)
        self.fused = fused
        self.advanced = advanced
        self.lengths = {}
        assert net.channels == (4, 8, 16, 32, 64)
        self.size = 0
        self.ops = []
        self.params = {}
        self.meta = []
        muon = {id(p) for p in split_parameters(net)[0]}
        for p in net.parameters():
            t = self.alloc(p.shape)
            self.params[id(p)] = t
            self.meta.append([t.offset, p.size(0), p.numel()//p.size(0), int(id(p) in muon)])
        self.num_params = self.size
        self.x = self.alloc((batch, h, w, 3))
        self.targets = [self.alloc((batch, h-24, w, 2)) for _ in range(2)]
        self.outputs = self.model(net)
        assert all(y.shape == (batch, h, w, 2) for y in self.outputs)
        if compact:
            self.reuse()
        self.config = [self.size, len(self.ops), self.num_params, len(self.meta), batch, h, w,
                       *[t.offset for t in self.outputs + self.targets]]
        assert self.size < 2**31
        self.grad_size = self.size
        self.input_grad = self.x.offset

    def backward_plan(self, input_grad):
        """Give full-write gradients a reusable scratch suffix; clear only accumulators.

        Offsets 1..4 in each instruction are still activation offsets. The CUDA
        backward reads a parallel four-offset table at cfg+16. The mask in the
        high bits of op says which destination can be overwritten, not summed.
        """
        uses = Counter(v for op in self.ops for v in op[1:4] if v>=self.num_params)
        replace = set()
        for op in self.ops:
            kind, x, w, b = op[:4]
            if kind in (3,4,5,6,7,8,9,10,11,12,13,14,20,21,22) or (kind==1 and op[15]>1):
                if uses[x]==1 and (kind!=14 or op[6]==op[7]):
                    replace.add(x)
            if kind in (10,11,20,21,22) and uses[w]==1 and (kind>=20 or op[5]==op[6]):
                replace.add(w)
            if kind==21 and uses[b]==1:
                replace.add(b)
        # At a fork keep the gradient until all contributing paths are complete.
        start = self.num_params
        addresses = {}
        if not input_grad:
            # The only legal RGB consumers are stem (dW only) and pool
            # (skipped on reverse). Reject changes before an omitted dX slot
            # could ever be used as an accumulator by another instruction.
            rgb = [op for op in self.ops if self.x.offset in op[1:4]]
            if (len(rgb)!=2 or rgb[0][0]!=1 or rgb[0][8]!=3 or
                    rgb[1][0]!=2 or rgb[1][6]!=384 or
                    any(op[1]!=self.x.offset for op in rgb)):
                raise ValueError('Unexpected RGB gradient consumer')
        for v in sorted(set(uses).difference(replace) | {t.offset for t in self.outputs}):
            addresses[v] = start
            if v!=self.x.offset or input_grad:
                start += self.lengths[v]
        self.input_grad = addresses[self.x.offset] if input_grad else None
        self.grad_size = start
        live, reverse = {}, []
        for op in reversed(self.ops):
            for i,v in enumerate(op[1:4]):
                if v not in replace:
                    continue
                op[0] |= 256 << i
                pos, length = start, self.lengths[v]
                for lo,hi in sorted(live.values()):
                    if lo-pos>=length:
                        break
                    pos=hi
                live[v] = pos,pos+length
                addresses[v] = pos
                self.grad_size = max(self.grad_size, pos+length)
            reverse.append([addresses[v] if v>=self.num_params else v for v in op[1:5]])
            # Concat segments share an output gradient; retain until the first writer.
            if op[0]&255 != 14 or op[10]==0:
                live.pop(op[4],None)
        self.config.extend([start, int(input_grad), *[addresses[t.offset] for t in self.outputs], 0])
        assert len(self.config)==16 and not live
        for row in reversed(reverse):
            self.config.extend(row)

    def alloc(self, shape):
        t = T(self.size, tuple(shape))
        self.lengths[t.offset] = prod(shape)
        self.size += prod(shape)
        return t

    def reuse(self):
        # Inference: linear-scan first-fit allocator. Multiple writes to one
        # concat destination share a lifetime. Never alias live operands.
        start = self.x.offset+self.lengths[self.x.offset] if self.advanced else self.targets[-1].offset+self.lengths[self.targets[-1].offset]
        last = {ptr:i for i,op in enumerate(self.ops) for ptr in op[1:5] if ptr >= start}
        last.update({t.offset:len(self.ops) for t in self.outputs})
        # The fused 7→8 projection and RMS read the original input until
        # the end of both instructions. Avoid aliasing x with the RMS output.
        for i,op in enumerate(self.ops):
            if op[0]==9 and op[6:8]==[7,8]:
                last[op[1]]=max(i+1,last[op[1]])
        remap, live = {}, {}
        self.size = start
        for i, op in enumerate(self.ops):
            live = {k:v for k,v in live.items() if last[k] >= i}
            output = op[4]
            if output not in live:
                pos, length = start, self.lengths[output]
                for lo,hi in sorted(live.values()):
                    if lo-pos >= length:
                        break
                    pos = hi
                remap[output] = pos
                live[output] = pos,pos+length
                self.size = max(self.size, pos+length)
            op[1:5] = [remap[ptr] if ptr>=start else ptr for ptr in op[1:5]]
        self.outputs = [T(remap[t.offset], t.shape) for t in self.outputs]

    def emit(self, op, x, shape, *args, w=None, b=None, out=None):
        y = out or self.alloc(shape)
        def off(t):
            if t is None:
                return -1
            return (t if isinstance(t, T) else self.params[id(t)]).offset
        code = [op, off(x), off(w), off(b), off(y), *args]
        assert len(code) <= 16
        self.ops.append(code + [0]*(16-len(code)))
        return y

    def conv(self, x, m):
        B, H, W, C = x.shape
        K = m.out_channels
        sh, sw = m.stride
        assert m.bias is None and m.in_channels == C and m.groups in (1, C)
        return self.emit(1, x, (B, (H+sh-1)//sh, (W+sw-1)//sw, K), B,H,W,C,K,*m.kernel_size,
                         sh,sw,m.dilation[0],m.groups, w=m.weight)

    def resize(self, x, op):
        B,H,W,C = x.shape
        K = C//4 if op == 4 else C
        dims = (B,H//2,W//2,K) if op == 2 else (B,H*2,W*2,K)
        return self.emit(op, x, dims, B,H,W,C,K)

    def linear(self, x, m):
        C,K = m.in_features, m.out_features
        assert x.shape[-1] == C
        return self.emit(9, x, (*x.shape[:-1], K), prod(x.shape[:-1]), C,K, w=m.weight,b=m.bias)

    def norm(self, x, m, code):
        if code==8:
            assert m.num_groups == x.shape[-1] == 4
        assert m.eps == {5:1e-5,6:1e-6,7:1e-5,8:1e-3}[code]
        return self.emit(code, x, x.shape, *x.shape, getattr(m, 'num_groups', 1),
                         w=m.weight, b=getattr(m, 'bias', None))

    def cat(self, *xs):
        shape = xs[0].shape[:-1]
        width = sum(t.shape[-1] for t in xs)
        y = self.alloc((*shape, width))
        pos = 0
        for x in xs:
            assert x.shape[:-1] == shape
            c = x.shape[-1]
            self.emit(14, x, y.shape, prod(shape), c, c, width, 0, pos, out=y)
            pos += c
        return y

    def point(self, op, x, other=None, repeat=1):
        # For a broadcast, repeat each contiguous row of 'width' values 'repeat' times.
        n = prod(x.shape)
        width = n if other is None else prod(other.shape)
        assert n % width == 0 and (repeat == 1 or n == width*repeat)
        return self.emit(op, x, x.shape, n, width//(x.shape[0] if repeat > 1 else 1), repeat, w=other)

    def fusion(self, x, m):
        for layer in (m.spatial if isinstance(m.spatial, nn.Sequential) else [m.spatial]):
            x = self.conv(x, layer)
        return self.norm(self.linear(x, m.mix), m.norm, 5)

    def mixer(self, x, block):
        B,H,W,C = x.shape
        if self.advanced:
            # Three adjacent depthwise weight banks; the first quarter is identity.
            layers = list(block.spatial.branches)[1:]
            bank = self.params[id(layers[0].weight)]
            assert all(self.params[id(m.weight)].offset == bank.offset+i*9*(C//4)
                       for i,m in enumerate(layers))
            mixed = self.emit(23,x,x.shape,B,H,W,C,*(m.dilation[0] for m in layers),w=bank)
        else:
            parts, pos = [], 0
            for c, m in zip(block.spatial.split_sizes, block.spatial.branches, strict=True):
                z = self.emit(14, x, (B,H,W,c), B*H*W, c, C, c, pos, 0)
                parts.append(z if isinstance(m, nn.Identity) else self.conv(z, m))
                pos += c
            mixed = self.cat(*parts)
        z = self.norm(mixed, block.mlp[0], 6)
        mlp = block.mlp[1]
        gate = self.linear(z, mlp.gate)
        if self.fused:
            mixed = self.point(22, gate, self.linear(z, mlp.value))
        else:
            mixed = self.point(11, self.point(13, gate), self.linear(z, mlp.value))
        z = self.linear(mixed, mlp.proj)
        pooled = self.emit(17, z, (B,1,C,1), B,H*W,C)
        eca = self.emit(1, pooled, pooled.shape, B,1,C,1,1,1,3,1,1,1,1, w=block.eca.weight)
        if self.advanced:
            scale = self.params[id(block.layer_scale)]
            return self.emit(24,x,x.shape,B,H*W,C,scale.offset,w=z,b=eca)
        z = self.point(11, z, self.point(12, eca), H*W)
        return self.point(10, x, self.point(11, z, block.layer_scale))

    def transpose(self, x):
        B,M,N = x.shape
        return self.emit(16, x, (B,N,M), B,M,N)

    def mm(self, a, b, share=1):
        B,M,K = a.shape
        N = b.shape[-1]
        assert b.shape == (B//share,K,N)
        return self.emit(19, a, (B,M,N), B,M,K,N,share, w=b)

    def attention(self, x, m):
        B,H,W,C = x.shape
        P = H*W//8
        def patches(t):
            return self.emit(15, t, (B*8,P,C), B,H,W,C,0)
        cam = patches(self.linear(x, m.conv_cam))
        px = patches(x)
        conf = self.point(12, self.emit(17, cam, (B*8,C,1), B*8,P,C))
        soft = self.emit(18, cam, cam.shape, B*8,P,C)
        local = self.mm(self.transpose(soft), px)
        local = self.emit(11, local, local.shape, B*8*C*C, 1, C, w=conf)
        bins = self.transpose(local.view(B,8,C*C))
        mixed = self.transpose(self.linear(bins, m.gcn.conv1)).view(B*8,C,C)
        local = self.linear(self.point(13, self.point(10, local, mixed)), m.gcn.conv2)
        glob = self.linear(self.transpose(local.view(B,8,C*C)), m.fuse).view(B,C,C)
        q = self.linear(px, m.proj_query)
        k = self.linear(local, m.proj_key)
        v = self.linear(self.point(13, glob), m.proj_value)
        scores = self.mm(q, self.transpose(k))
        prob = self.emit(18, scores, scores.shape, B*8*P,C,1)
        z = self.linear(self.mm(prob, v, 8), m.conv_out[0])
        z = self.emit(15, z, x.shape, B,H,W,C,1)
        return self.point(10, x, self.norm(z, m.conv_out[1], 5))

    def up(self, x, skip, m):
        x = self.resize(self.linear(x, m.mix), 3)
        x = self.norm(self.point(10, x, self.conv(x, m.spatial)), m.norm, 8)
        if m.linear_fusion:
            gate = self.linear(self.cat(x, skip), m.gate)
            skip = self.linear(skip, m.skip_proj)
            if self.fused:
                return self.emit(21, x, x.shape, prod(x.shape), w=skip, b=gate)
        elif self.fused:
            assert x.shape[-1] == 4
            assert self.params[id(m.gate_bias)].offset == self.params[id(m.gate_scale)].offset + 4
            return self.emit(20, x, x.shape, prod(x.shape), w=skip, b=m.gate_scale)
        else:
            gate = self.point(10, self.point(11, x, m.gate_scale), m.gate_bias)
        return self.point(10, x, self.point(11, self.point(12, gate), skip))

    def model(self, net):
        e = net.encoder
        stem = self.norm(self.conv(self.x, e.level1.conv), e.level1.bn, 5)
        half = self.resize(self.x, 2)
        fine = self.fusion(self.cat(stem, half), e.b1)
        a = self.fusion(fine, e.level2_0)
        coarse = self.fusion(self.cat(self.mixer(a, e.level2[0]), a, self.resize(half, 2)), e.b2)
        a = self.fusion(coarse, e.level3_0)
        x = self.fusion(self.cat(a, self.mixer(a, e.level3[0])), e.b3)
        x = self.attention(x, net.caam)
        x = self.norm(self.linear(x, net.conv_caam[0]), net.conv_caam[1], 7)
        skip = net.skip_projection
        coarse = self.linear(coarse, skip.coarse)
        outputs = []
        for d, layer in [(net.decoder_da, skip.fine_da), (net.decoder_ll, skip.fine_ll)]:
            z = self.up(self.up(x, coarse, d.coarse), self.linear(fine, layer), d.fine)
            outputs.append(self.resize(self.linear(z, d.classifier), 4 if d.directional else 3))
        return outputs

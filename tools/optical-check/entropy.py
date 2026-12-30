"""Independent baseline, single interleaved scan, no restart intervals. No IDCT."""
from pathlib import Path
import sys

def walk(path):
    data = path.read_bytes()
    u16 = lambda v: int.from_bytes(v[:2], "big")
    assert data[:2] == b'\xff\xd8'
    pos, tables = 2, {}
    while True:
        assert data[pos] == 255
        code = data[pos+1]
        size = u16(data[pos+2:pos+4])
        p = data[pos+4:pos+2+size]
        assert size >= 2 and len(p) == size-2
        pos += 2+size
        if code == 192:
            assert p[0] == 8 and p[5] == 3
            h,w = u16(p[1:]),u16(p[3:])
            sampling = dict(zip(p[6::3],p[7::3]))
            assert list(sampling.values()) == [34,17,17]
        if code == 196:
            while p:
                t, counts, p = p[0],p[1:17],p[17:]
                table, n = {}, 0
                for length,count in enumerate(counts,1):
                    for v in p[:count]:
                        table[f'{n:0{length}b}'] = v
                        n += 1
                    p = p[count:]
                    n *= 2
                tables[t] = table
        assert code != 221
        if code == 218:
            assert p[0]==3 and p[-3:] == b'\0?\0'
            blocks = []
            for i in (1,3,5):
                s,t = sampling[p[i]],p[i+1]
                blocks += [(tables[t>>4],tables[16+(t&15)])]*((s>>4)*(s&15))
            break
    assert data[-2:] == b'\xff\xd9'
    stream = data[pos:-2]
    assert stream.count(255)==stream.count(b'\xff\x00')
    bits = ''.join(map('{:08b}'.format,stream.replace(b'\xff\0',b'\xff')))
    k = 0
    def symbol(table):
        nonlocal k
        for length in range(1,17):
            v = table.get(bits[k:k+length])
            if v is not None:
                k += length
                return v
        raise ValueError('invalid Huffman prefix')
    mcus = ((w+15)//16)*((h+15)//16)
    for _ in range(mcus):
        for dc,ac in blocks:
            size = symbol(dc)
            assert size<=11
            k += size
            z = 1
            while z<64:
                v = symbol(ac)
                if v==0: break
                assert v==240 or 1<=v%16<=10
                z += 1+(v>>4)
                k += v%16
                assert z<=64
    assert k <= len(bits)
    print(path.name,mcus,len(blocks)*mcus,k,len(bits),repr(bits[k:]),data[-12:].hex(),flush=True)
    assert bits[k:] == ('11111111' if path.name=='100_7108.JPG' else '1'*(-k%8))

print('file mcus blocks consumed_bits available_bits residue tail')
for name in sys.argv[1:]: walk(Path(name))

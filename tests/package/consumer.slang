// SPDX-License-Identifier: MIT
import cynpg;
import cynnl;
[[vk::binding(0,0)]] RWStructuredBuffer<float> result;
[shader("compute")][numthreads(64,1,1)]
void ConsumerMain(uint3 gid:SV_GroupID,uint3 gtid:SV_GroupThreadID) {
    uint i=cynnlLinearThreadIndex(gid,gtid,64);uint rng=cynpgStreamSeed(i,7);
    CynpgMixture m;m.count=1;m.lobes[0].direction=float3(0,0,1);m.lobes[0].concentration=0;m.lobes[0].weight=1;
    m.lobes[0].reserved0=0;m.lobes[0].reserved1=0;m.lobes[0].reserved2=0;
    result[i]=cynpgEvalVmfMixturePdf(m,float3(0,0,1))+0*cynpgUniform(rng);
}

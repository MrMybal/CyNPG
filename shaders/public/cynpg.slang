// SPDX-License-Identifier: MIT
module cynpg;
__exported import cynpg_math;
import cynnl;

// Bind live EMA BufferSlices from VkNpgSession::inlineBuffers(), without copying.
// Universal FP16 path. Batched dispatches delegate backend selection to CyNNL.
public CynpgMixture cynpgQueryInlineFp16(
    float inputVector[CYNNL_MAX_HIDDEN],uint sliceCount,uint encodedDim,uint numLayers,uint lobeCount,float kmax,
    StructuredBuffer<CynnlEncodingSliceDesc> slices,StructuredBuffer<CynnlGridLevelDesc> levels,
    ByteAddressBuffer encodingHalf,StructuredBuffer<CynnlLayerDesc> layers,ByteAddressBuffer weightsHalf) {
    float activation[CYNNL_MAX_HIDDEN];
    cynnlEncodeCompositeFp16(sliceCount,encodedDim,slices,levels,encodingHalf,0,inputVector,activation);
    CynnlActivationParams ap;ap.leakyAlpha=.01;ap.softplusBeta=1;ap.safeExpMaxLog=10;
    cynnlMlpEvalFp16(numLayers,0,layers,weightsHalf,ap,activation);
    float raw[48];for(uint j=0;j<5*lobeCount;++j) raw[j]=activation[j];
    return cynpgDecodeVmf(raw,lobeCount,kmax);
}

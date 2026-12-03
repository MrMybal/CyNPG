// SPDX-License-Identifier: MIT
module cynpg;
__exported import cynpg_math;
import cynnl;

// Inline guide query on the CyNNL 0.3 inline contract (cynnl_inline_eval): bind the descriptor and the
// five FP16 buffers returned by VkNpgSession::inlineBindings() (InlinePath::Fp16 order), without copying.
// Dimensions, per-network strides and activation parameters all come from `desc`, so they always match
// the batched path. Universal FP16 evaluator; batched dispatches delegate backend selection to CyNNL.
public CynpgMixture cynpgQueryInlineFp16(
    CynnlInlineEvalDesc desc,uint lobeCount,float kmax,float inputVector[CYNNL_MAX_HIDDEN],
    StructuredBuffer<CynnlEncodingSliceDesc> slices,StructuredBuffer<CynnlGridLevelDesc> levels,
    ByteAddressBuffer encodingHalf,StructuredBuffer<CynnlLayerDesc> layers,ByteAddressBuffer weightsHalf) {
    float activation[CYNNL_MAX_HIDDEN];
    cynnlEvalInlineFp16(desc,0,slices,levels,encodingHalf,layers,weightsHalf,inputVector,activation);
    float raw[48];for(uint j=0;j<48;++j) raw[j]=j<5*lobeCount?activation[j]:0;
    return cynpgDecodeVmf(raw,lobeCount,kmax);
}

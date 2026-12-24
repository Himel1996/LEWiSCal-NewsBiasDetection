"""Text-masker sensitivity: prevent overlapping Unicode offsets duplicating text."""
import numpy as np
import shap
class SourcePreservingText(shap.maskers.Text):
 def token_segments(self,s):
  d=self.tokenizer(s,return_offsets_mapping=True);offsets=d['offset_mapping'];parts=[];cursor=0
  for i,offset in enumerate(offsets):
   a,b=offset or (0,0);next_start=(offsets[i+1] or (0,0))[0] if i+1<len(offsets) else b
   end=max(cursor,min(len(s),max(b,next_start)));parts.append(s[cursor:end]);cursor=end
  if cursor<len(s):
   j=max(i for i,v in enumerate(parts) if v);parts[j]+=s[cursor:]
  assert ''.join(parts)==s
  return parts,d['input_ids']
 def invariants(self,s):
  mask=super().invariants(s);self._update_s_cache(s)
  return mask | (self._segments_s=='')[None,:]
 def __call__(self,mask,s):
  mask=self._standardize_mask(mask,s).copy();self._update_s_cache(s);mask[self._segments_s=='']=True
  if np.all(mask):return (np.array([s]),)
  return super().__call__(mask,s)

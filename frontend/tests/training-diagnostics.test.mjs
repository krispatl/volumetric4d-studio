import { test } from 'node:test';
import assert from 'node:assert/strict';
import { isCalibratedMultiview, parseTrainingReport } from '../src/viewer/trainingReportData.ts';

test('R5 master count is separate from mobile active budget',()=>{
  assert.equal(parseTrainingReport({point_count:1200000,selected_step:16000,training_config:{fidelity:true,fidelity_revision:5}}).point_count,1200000);
  assert.equal(parseTrainingReport({point_count:1200001,selected_step:1}),null);
});

test('optional malformed diagnostics cannot crash a valid scene',()=>{
  for(const value of [null, [], {}, {point_count:Infinity,selected_step:2}]) assert.equal(parseTrainingReport(value),null);
  const result=parseTrainingReport({point_count:100,selected_step:2,
    actual_training_crop_sizes:{bad:'oops',good:[720,420],huge:[999999,1]},
    final_validation:{frames:[null,{frame:4},{frame:'../secret'},{frame:600}],masked_psnr_db:NaN}});
  assert.deepEqual(result.actual_training_crop_sizes,{good:[720,420]});
  assert.deepEqual(result.final_validation.frames,[{frame:4}]);
  assert.equal(result.final_validation.masked_psnr_db,undefined);
});

test('older report without the new metrics remains usable',()=>{
  const result=parseTrainingReport({point_count:120000,selected_step:5600,final_validation:null});
  assert.equal(result.point_count,120000);
  assert.equal(result.training_config.adaptive,false);
  assert.equal(result.final_validation,undefined);
  assert.equal(result.validation_preview_frames,undefined);
});

test('source finishing cannot overwrite or masquerade as withheld scores',()=>{
  const result=parseTrainingReport({point_count:400000,selected_step:15600,
    training_config:{fidelity:true,fidelity_revision:4},diagnostic_phase:'all_observations_fit',
    final_validation:{frames:[{frame:14}],masked_psnr_db:26},
    fitted_observations:{frames:[{frame:14,alpha_iou:.98},null],masked_psnr_db:32}});
  assert.equal(result.diagnostic_phase,'all_observations_fit');
  assert.equal(result.final_validation.masked_psnr_db,26);
  assert.equal(result.fitted_observations.masked_psnr_db,32);
  assert.deepEqual(result.fitted_observations.frames,[{frame:14,alpha_iou:.98}]);
});

test('worst-frame previews retain explicit order and reject invalid file indices',()=>{
  const result=parseTrainingReport({point_count:300,selected_step:16000,
    camera_model:'fixed_capture_orthographic_gauge',
    validation_preview_frames:[24,19,24,null,'../raw',-1,600,4,9,14,29,34]});
  assert.deepEqual(result.validation_preview_frames,[24,19,4,9,14,29]);
  assert.equal(result.camera_model,'fixed_capture_orthographic_gauge');
});

test('MV1 diagnostics retain camera identity and disable monocular actions',()=>{
  const result=parseTrainingReport({point_count:400000,selected_step:800,
    camera_model:'calibrated_pinhole',training_config:{fidelity:true,fidelity_revision:'MV1',render_size:1536,detail_size:4096},
    effective_patch_size:768,camera_training_updates:{front:400,side:400,bad:-1,infinite:Infinity},
    validation_preview_cameras:[{image:0,camera:'front',frame:4},{image:1,camera:'side',frame:4},{image:'../bad',camera:'bad',frame:4}],
    final_validation:{frames:[{frame:4,camera:'front',alpha_iou:.9},{frame:4,camera:'side',alpha_iou:.7}]}});
  assert.equal(isCalibratedMultiview(result),true);
  assert.equal(result.training_config.fidelity_revision,undefined);
  assert.equal(result.training_config.render_size,1536);
  assert.equal(result.effective_patch_size,768);
  assert.deepEqual(result.camera_training_updates,{front:400,side:400});
  assert.deepEqual(result.validation_preview_cameras,[{image:0,camera:'front',frame:4},{image:1,camera:'side',frame:4}]);
  assert.equal(result.final_validation.frames[1].camera,'side');
  assert.equal(isCalibratedMultiview(parseTrainingReport({point_count:400000,selected_step:800,training_config:{fidelity:true,fidelity_revision:5}})),false);
});

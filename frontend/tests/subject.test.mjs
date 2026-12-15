import {test} from 'node:test';
import assert from 'node:assert/strict';
import {subjectAt} from '../src/capture/subject.ts';
import {parseTrainingReport} from '../src/viewer/trainingReportData.ts';
import {parseSelectionReport} from '../src/capture/selectionReport.ts';

test('subject point maps a scaled portrait or landscape canvas without flipping',()=>{
  assert.deepEqual(subjectAt(150,250,{left:50,top:50,width:200,height:400}),{x:.5,y:.5});
  assert.deepEqual(subjectAt(50,50,{left:50,top:50,width:400,height:200}),{x:0,y:0});
  assert.equal(subjectAt(49,50,{left:50,top:50,width:400,height:200}),null);
  assert.equal(subjectAt(NaN,0,{left:0,top:0,width:1,height:1}),null);
  assert.equal(subjectAt(0,0,{left:0,top:0,width:0,height:1}),null);
});
test('optional matte diagnostics tolerate malformed data and skipped observations',()=>{
  for(const bad of [null,{}, {source_size:[1920,1080],fps:'30',previews:[],diagnostics:[]},
    {source_size:[1920,1080],fps:Infinity,previews:[],diagnostics:[]}]) assert.equal(parseSelectionReport(bad),null);
  const report=parseSelectionReport({source_size:[1920,1080],fps:30,
    previews:[0,0,20,-1,600,'../secret'],diagnostics:[null,{subject_box:[0,0,0,0]},
      {subject_box:[10,20,100,800]},{subject_box:[0,0,9999,9999]}]});
  assert.deepEqual(report.previews,[0,20]);
  assert.deepEqual(report.diagnostics,[{subject_box:[10,20,100,800]}]);
});
test('Fidelity diagnostics permit genuine 4K targets and 600-frame clips',()=>{
  const report=parseTrainingReport({point_count:400000,selected_step:16000,actual_training_crop_sizes:{'599':[3840,2160]},final_validation:{frames:[{frame:599},{frame:600}]}});
  assert.deepEqual(report.actual_training_crop_sizes,{'599':[3840,2160]});
  assert.deepEqual(report.final_validation.frames,[{frame:599}]);
});
test('individual weak validation frames remain visible alongside averages',()=>{
  const report=parseTrainingReport({point_count:250000,selected_step:6800,
    final_validation:{frames:[{frame:19,alpha_iou:.46},{frame:24,alpha_iou:.32},{frame:29,alpha_iou:NaN}]}});
  assert.deepEqual(report.final_validation.frames,[{frame:19,alpha_iou:.46},{frame:24,alpha_iou:.32},{frame:29}]);
});

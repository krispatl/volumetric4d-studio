using System;
using System.Collections.Concurrent;
using System.IO;
using System.Threading;
using System.Threading.Tasks;

// Bounded telemetry only. No Unity APIs or rendering work on this worker.
public sealed class TimingLogWriter
{
    readonly BlockingCollection<string> queue=new(8);
    readonly Task worker;
    string error;
    int dropped;
    public string Error=>Volatile.Read(ref error);
    public int Dropped=>Volatile.Read(ref dropped);
    public TimingLogWriter(string path)
    {
        worker=Task.Run(()=>{
            foreach(string line in queue.GetConsumingEnumerable()){
                try{File.AppendAllText(path,line+"\n");}
                catch(Exception e) when(e is IOException||e is UnauthorizedAccessException){Volatile.Write(ref error,e.Message);}
            }
        });
    }
    public void Write(string line){if(!queue.TryAdd(line))Interlocked.Increment(ref dropped);}
    // Main thread never waits for disk. Tests may await the returned task.
    public Task Complete(){queue.CompleteAdding();return worker;}
}

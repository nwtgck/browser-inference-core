// This code implements the `-sMODULARIZE` settings by taking the generated
// JS program code (INNER_JS_CODE) and wrapping it in a factory function.

// When targeting node and ES6 we use `await import ..` in the generated code
// so the outer function needs to be marked as async.
async function createStableDiffusionCore(moduleArg = {}) {
  var Module = moduleArg;
// include: shell.js
// include: minimum_runtime_check.js
(function() {
  // "30.0.0" -> 300000
  function humanReadableVersionToPacked(str) {
    str = str.split('-')[0]; // Remove any trailing part from e.g. "12.53.3-alpha"
    var vers = str.split('.').slice(0, 3);
    while(vers.length < 3) vers.push('00');
    vers = vers.map((n, i, arr) => n.padStart(2, '0'));
    return vers.join('');
  }
  // 300000 -> "30.0.0"
  var packedVersionToHumanReadable = n => [n / 10000 | 0, (n / 100 | 0) % 100, n % 100].join('.');

  var TARGET_NOT_SUPPORTED = 2147483647;

  // Note: We use a typeof check here instead of optional chaining using
  // globalThis because older browsers might not have globalThis defined.

  // We skip the node version checking when running on Bun/Deno since the node
  // version they report doesn't seem to be useful.
  if (typeof process !== 'undefined' && !process.versions?.bun && typeof Deno == "undefined") {
    var currentNodeVersion = process.versions?.node ? humanReadableVersionToPacked(process.versions.node) : TARGET_NOT_SUPPORTED;
    if (currentNodeVersion < 240000) {
      throw new Error(`This emscripten-generated code requires node v${ packedVersionToHumanReadable(240000) } (detected v${packedVersionToHumanReadable(currentNodeVersion)})`);
    }
  }

  var userAgent = typeof navigator !== 'undefined' && navigator.userAgent;
  if (!userAgent) {
    return;
  }

  var currentSafariVersion = userAgent.includes("Safari/") && !userAgent.includes("Chrome/") && userAgent.match(/Version\/(\d+\.?\d*\.?\d*)/) ? humanReadableVersionToPacked(userAgent.match(/Version\/(\d+\.?\d*\.?\d*)/)[1]) : TARGET_NOT_SUPPORTED;
  if (currentSafariVersion < TARGET_NOT_SUPPORTED) {
    throw new Error(`This page was compiled without support for Safari browser. Pass -sMIN_SAFARI_VERSION=${currentSafariVersion} or lower to enable support for this browser.`);
  }
  if (currentSafariVersion < 2147483647) {
    throw new Error(`This emscripten-generated code requires Safari v${ packedVersionToHumanReadable(2147483647) } (detected v${currentSafariVersion})`);
  }

  var currentFirefoxVersion = userAgent.match(/Firefox\/(\d+(?:\.\d+)?)/) ? parseFloat(userAgent.match(/Firefox\/(\d+(?:\.\d+)?)/)[1]) : TARGET_NOT_SUPPORTED;
  if (currentFirefoxVersion < 134) {
    throw new Error(`This emscripten-generated code requires Firefox v134 (detected v${currentFirefoxVersion})`);
  }

  var currentChromeVersion = userAgent.match(/Chrome\/(\d+(?:\.\d+)?)/) ? parseFloat(userAgent.match(/Chrome\/(\d+(?:\.\d+)?)/)[1]) : TARGET_NOT_SUPPORTED;
  if (currentChromeVersion < 133) {
    throw new Error(`This emscripten-generated code requires Chrome v133 (detected v${currentChromeVersion})`);
  }
})();

// end include: minimum_runtime_check.js
// The Module object: Our interface to the outside world. We import
// and export values on it. There are various ways Module can be used:
// 1. Not defined. We create it here
// 2. A function parameter, function(moduleArg) => Promise<Module>
// 3. pre-run appended it, var Module = {}; ..generated code..
// 4. External script tag defines var Module.
// We need to check if Module already exists (e.g. case 3 above).
// Substitution will be replaced with actual code on later stage of the build,
// this way Closure Compiler will not mangle it (e.g. case 4. above).
// Note that if you want to run closure, and also to use Module
// after the generated code, you will need to define   var Module = {};
// before the code. Then that object will be used in the code, and you
// can continue to use Module afterwards as well.

// Determine the runtime environment we are in. You can customize this by
// setting the ENVIRONMENT setting at compile time (see settings.js).

// Attempt to auto-detect the environment
var ENVIRONMENT_IS_WEB = !!globalThis.window;
var ENVIRONMENT_IS_WORKER = !!globalThis.WorkerGlobalScope;
// N.b. Electron.js environment is simultaneously a NODE-environment, but
// also a web environment.
var ENVIRONMENT_IS_NODE = globalThis.process?.versions?.node && globalThis.process?.type != 'renderer';
var ENVIRONMENT_IS_SHELL = !ENVIRONMENT_IS_WEB && !ENVIRONMENT_IS_NODE && !ENVIRONMENT_IS_WORKER;

if (ENVIRONMENT_IS_NODE) {
  // When building an ES module `require` is not normally available.
  // We need to use `createRequire()` to construct the require()` function.
  const { createRequire } = await import('node:module');
  /** @suppress{duplicate} */
  var require = createRequire(import.meta.url);

}

// --pre-jses are emitted after the Module integration code, so that they can
// refer to Module (if they choose; they can also define Module)


var programArgs = [];
var thisProgram = './this.program';
var quit_ = (status, toThrow) => {
  throw toThrow;
};

var _scriptName = import.meta.url;

// `/` should be present at the end if `scriptDirectory` is not empty
var scriptDirectory = '';
function locateFile(path) {
  if (Module['locateFile']) {
    return Module['locateFile'](path, scriptDirectory);
  }
  return scriptDirectory + path;
}

// Hooks that are implemented differently in different runtime environments.
var readAsync, readBinary;

if (ENVIRONMENT_IS_NODE) {
  const isNode = globalThis.process?.versions?.node && globalThis.process?.type != 'renderer';
  if (!isNode) throw new Error('not compiled for this environment (did you build to HTML and try to run it not on the web, or set ENVIRONMENT to something - like node - and run it someplace else - like on the web?)');

  // These modules will usually be used on Node.js. Load them eagerly to avoid
  // the complexity of lazy-loading.
  var fs = require('node:fs');

  if (_scriptName.startsWith('file:')) {
    scriptDirectory = require('node:path').dirname(require('node:url').fileURLToPath(_scriptName)) + '/';
  }

// include: node_shell_read.js
readBinary = (filename) => {
  // We need to re-wrap `file://` strings to URLs.
  filename = isFileURI(filename) ? new URL(filename) : filename;
  var ret = fs.readFileSync(filename);
  assert(Buffer.isBuffer(ret));
  return ret;
};

readAsync = async (filename, binary = true) => {
  // See the comment in the `readBinary` function.
  filename = isFileURI(filename) ? new URL(filename) : filename;
  var ret = fs.readFileSync(filename, binary ? undefined : 'utf8');
  assert(binary ? Buffer.isBuffer(ret) : typeof ret == 'string');
  return ret;
};
// end include: node_shell_read.js
  if (process.argv.length > 1) {
    thisProgram = process.argv[1].replace(/\\/g, '/');
  }

  programArgs = process.argv.slice(2);

  quit_ = (status, toThrow) => {
    process.exitCode = status;
    throw toThrow;
  };

} else
if (ENVIRONMENT_IS_SHELL) {

} else

// Note that this includes Node.js workers when relevant (pthreads is enabled).
// Node.js workers are detected as a combination of ENVIRONMENT_IS_WORKER and
// ENVIRONMENT_IS_NODE.
if (ENVIRONMENT_IS_WEB || ENVIRONMENT_IS_WORKER) {
  try {
    scriptDirectory = new URL('.', _scriptName).href; // includes trailing slash
  } catch {
    // Must be a `blob:` or `data:` URL (e.g. `blob:http://site.com/etc/etc`), we cannot
    // infer anything from them.
  }

  if (!(globalThis.window || globalThis.WorkerGlobalScope)) throw new Error('not compiled for this environment (did you build to HTML and try to run it not on the web, or set ENVIRONMENT to something - like node - and run it someplace else - like on the web?)');

  {
// include: web_or_worker_shell_read.js
if (ENVIRONMENT_IS_WORKER) {
    readBinary = (url) => {
      var xhr = new XMLHttpRequest();
      xhr.open('GET', url, false);
      xhr.responseType = 'arraybuffer';
      xhr.send(null);
      return new Uint8Array(/** @type{!ArrayBuffer} */(xhr.response));
    };
  }

  readAsync = async (url) => {
    assert(!isFileURI(url), "readAsync does not work with file:// URLs");
    var response = await fetch(url, { credentials: 'same-origin' });
    if (response.ok) {
      return response.arrayBuffer();
    }
    throw new Error(response.status + ' : ' + response.url);
  };
// end include: web_or_worker_shell_read.js
  }
} else
{
  throw new Error('environment detection error');
}

var out = console.log.bind(console);
var err = console.error.bind(console);

var IDBFS = 'IDBFS is no longer included by default; build with -lidbfs.js';
var PROXYFS = 'PROXYFS is no longer included by default; build with -lproxyfs.js';
var WORKERFS = 'WORKERFS is no longer included by default; build with -lworkerfs.js';
var FETCHFS = 'FETCHFS is no longer included by default; build with -lfetchfs.js';
var ICASEFS = 'ICASEFS is no longer included by default; build with -licasefs.js';
var JSFILEFS = 'JSFILEFS is no longer included by default; build with -ljsfilefs.js';
var OPFS = 'OPFS is no longer included by default; build with -lopfs.js';

var NODEFS = 'NODEFS is no longer included by default; build with -lnodefs.js';

// perform assertions in shell.js after we set up out() and err(), as otherwise
// if an assertion fails it cannot print the message

assert(!ENVIRONMENT_IS_SHELL, 'shell environment detected but not enabled at build time (add `shell` to `-sENVIRONMENT` to enable)');

// end include: shell.js

// include: preamble.js
// === Preamble library stuff ===

// Documentation for the public APIs defined in this file must be updated in:
//    site/source/docs/api_reference/preamble.js.rst
// A prebuilt local version of the documentation is available at:
//    site/build/text/docs/api_reference/preamble.js.txt
// You can also build docs locally as HTML or other formats in site/
// An online HTML version (which may be of a different version of Emscripten)
//    is up at http://kripken.github.io/emscripten-site/docs/api_reference/preamble.js.html

var wasmBinary;

if (!globalThis.WebAssembly) {
  err('no native wasm support detected');
}

// Wasm globals

//========================================
// Runtime essentials
//========================================

// whether we are quitting the application. no code should run after this.
// set in exit() and abort()
var ABORT = false;

// set by exit() and abort().  Passed to 'onExit' handler.
// NOTE: This is also used as the process return code in shell environments
// but only when noExitRuntime is false.
var EXITSTATUS;

// In STRICT mode, we only define assert() when ASSERTIONS is set.  i.e. we
// don't define it at all in release modes.  This matches the behaviour of
// MINIMAL_RUNTIME.
// TODO(sbc): Make this the default even without STRICT enabled.
/** @type {function(*, string=)} */
function assert(condition, text) {
  if (!condition) {
    abort('Assertion failed' + (text ? ': ' + text : ''));
  }
}

// We used to include malloc/free by default in the past. Show a helpful error in
// builds with assertions.

/**
 * Indicates whether filename is delivered via file protocol (as opposed to http/https)
 * @noinline
 */
var isFileURI = (filename) => filename.startsWith('file://');

// include: runtime_common.js
// include: runtime_exceptions.js
// end include: runtime_exceptions.js
// include: runtime_debug.js
var runtimeDebug = true; // Switch to false at runtime to disable logging at the right times

// Used by XXXXX_DEBUG settings to output debug messages.
function dbg(...args) {
  if (!runtimeDebug && typeof runtimeDebug != 'undefined') return;
  // TODO(sbc): Make this configurable somehow.  Its not always convenient for
  // logging to show up as warnings.
  console.warn(...args);
}

// Endianness check
(() => {
  var h16 = new Int16Array(1);
  var h8 = new Int8Array(h16.buffer);
  h16[0] = 0x6373;
  if (h8[0] !== 0x73 || h8[1] !== 0x63) abort('Runtime error: expected the system to be little-endian! (Run with -sSUPPORT_BIG_ENDIAN to bypass)');
})();

function consumedModuleProp(prop) {
  var value = Module[prop];
  var msg = `Attempt to modify \`Module.${prop}\` after it has already been processed.  This can happen, for example, when code is injected via '--post-js' rather than '--pre-js'`;
  if (Array.isArray(value)) {
    value = new Proxy(value, {
      set(target, key, val) {
        abort(msg);
        return false;
      },
      defineProperty(target, key, descriptor) {
        abort(msg);
        return false;
      },
      deleteProperty(target, key) {
        abort(msg);
        return false;
      }
    });
  }
  Object.defineProperty(Module, prop, {
    configurable: true,
    get() { return value; },
    set() {
      abort(msg);
    }
  });
}

function makeInvalidEarlyAccess(name) {
  return () => assert(false, `call to '${name}' via reference taken before Wasm module initialization`);

}

function ignoredModuleProp(prop) {
  if (Object.getOwnPropertyDescriptor(Module, prop)) {
    abort(`\`Module.${prop}\` was supplied but \`${prop}\` not included in INCOMING_MODULE_JS_API`);
  }
}

// forcing the filesystem exports a few things by default
function isExportedByForceFilesystem(name) {
  return name === 'FS_createPath' ||
         name === 'FS_createDataFile' ||
         name === 'FS_createPreloadedFile' ||
         name === 'FS_preloadFile' ||
         name === 'FS_unlink' ||
         name === 'addRunDependency' ||
         // The old FS has some functionality that WasmFS lacks.
         name === 'FS_createLazyFile' ||
         name === 'FS_createDevice' ||
         name === 'removeRunDependency';
}

function missingLibrarySymbol(sym) {

  // Any symbol that is not included from the JS library is also (by definition)
  // not exported on the Module object.
  unexportedRuntimeSymbol(sym);
}

function unexportedRuntimeSymbol(sym) {
  if (!Object.getOwnPropertyDescriptor(Module, sym)) {
    Object.defineProperty(Module, sym, {
      configurable: true,
      get() {
        var msg = `'${sym}' was not exported. add it to EXPORTED_RUNTIME_METHODS (see the Emscripten FAQ)`;
        if (isExportedByForceFilesystem(sym)) {
          msg += '. Alternatively, forcing filesystem support (-sFORCE_FILESYSTEM) can export this for you';
        }
        abort(msg);
      },
    });
  }
}

// end include: runtime_debug.js
// include: runtime_stack_check.js
const stackCookie1 = 0x02135467;
const stackCookie2 = 0x89BACDFE;

// Initializes the stack cookie. Called at the startup of main and at the startup of each thread in pthreads mode.
function writeStackCookie() {
  var max = _emscripten_stack_get_end();
  assert((max & 3) == 0);
  // If the stack ends at address zero we write our cookies 4 bytes into the
  // stack.  This prevents interference with SAFE_HEAP and ASAN which also
  // monitor writes to address zero.
  if (max == 0) {
    max += 4;
  }
  // The stack grow downwards towards _emscripten_stack_get_end.
  // We write cookies to the final two words in the stack and detect if they are
  // ever overwritten.
  HEAPU32[((max)/4)] = stackCookie1;
  HEAPU32[(((max)+(4))/4)] = stackCookie2;
  // Also test the global address 0 for integrity.
  HEAPU32[((0)/4)] = 1668509029;
}

function u32ToHexString(num) {
  return '0x' + (num >>> 0).toString(16).padStart(8, '0');
}

function checkStackCookie() {
  if (ABORT) return;
  var max = _emscripten_stack_get_end();
  // See writeStackCookie().
  if (max == 0) {
    max += 4;
  }
  var val1 = HEAPU32[((max)/4)];
  var val2 = HEAPU32[(((max)+(4))/4)];
  if (val1 != stackCookie1 || val2 != stackCookie2) {
    abort(`Stack overflow! Stack cookie has been overwritten at ${ptrToString(max)}, expected hex dwords ${u32ToHexString(stackCookie2)} and ${u32ToHexString(stackCookie1)}, but received ${u32ToHexString(val2)} ${u32ToHexString(val1)}`);
  }
  // Also test the global address 0 for integrity.
  if (HEAPU32[((0)/4)] != 0x63736d65 /* 'emsc' */) {
    abort('Runtime error: The application has corrupted its heap memory area (address zero)!');
  }
}
// end include: runtime_stack_check.js
// Memory management

var runtimeInitialized = false;



// When ALLOW_MEMORY_GROWTH is enabled, the conversion from Wasm
// memory to ArrayBuffer requires some additional logic.
function getMemoryBuffer() {
  return wasmMemory.buffer;
}

function updateMemoryViews() {
  // If we already have a heap that is resizeable/growable buffer we don't
  // need to do anything in updateMemoryViews.
  if (HEAP8?.buffer?.resizable) return;
  var b = getMemoryBuffer();
  HEAP8 = new Int8Array(b);
  HEAP16 = new Int16Array(b);
  Module['HEAPU8'] = HEAPU8 = new Uint8Array(b);
  
  HEAP32 = new Int32Array(b);
  HEAPU32 = new Uint32Array(b);
  HEAPF32 = new Float32Array(b);
  HEAPF64 = new Float64Array(b);
  HEAP64 = new BigInt64Array(b);
  HEAPU64 = new BigUint64Array(b);
}

// include: memoryprofiler.js
// end include: memoryprofiler.js
// end include: runtime_common.js
assert(globalThis.Int32Array && globalThis.Float64Array && Int32Array.prototype.subarray && Int32Array.prototype.set,
       'JS engine does not provide full typed array support');

function preRun() {
  // No ATPRERUNS hooks
}

function initRuntime() {
  assert(!runtimeInitialized);
  runtimeInitialized = true;

  checkStackCookie();

  // Begin ATINITS hooks
  if (!Module['noFSInit'] && !FS.initialized) FS.init();
TTY.init();
  // End ATINITS hooks

  wasmExports['__wasm_call_ctors']();

  // Begin ATPOSTCTORS hooks
  FS.ignorePermissions = false;
  // End ATPOSTCTORS hooks

  checkStackCookie();
}

function postRun() {
  checkStackCookie();

  // No ATPOSTRUNS hooks
}

/**
 * @param {string|number=} what
 */
function abort(what) {
  Module['onAbort']?.(what);

  what = `Aborted(${what})`;
  // TODO(sbc): Should we remove printing and leave it up to whoever
  // catches the exception?
  err(what);

  ABORT = true;

  // Use a wasm runtime error, because a JS error might be seen as a foreign
  // exception, which means we'd run destructors on it. We need the error to
  // simply make the program stop.
  // FIXME This approach does not work in Wasm EH because it currently does not assume
  // all RuntimeErrors are from traps; it decides whether a RuntimeError is from
  // a trap or not based on a hidden field within the object. So at the moment
  // we don't have a way of throwing a wasm trap from JS. TODO Make a JS API that
  // allows this in the wasm spec.

  // Suppress closure compiler warning here. Closure compiler's builtin extern
  // definition for WebAssembly.RuntimeError claims it takes no arguments even
  // though it can.
  // TODO(https://github.com/google/closure-compiler/pull/3913): Remove if/when upstream closure gets fixed.
  // See above, in the meantime, we resort to wasm code for trapping.
  //
  // In case abort() is called before the module is initialized, wasmExports
  // and its exported '__trap' function is not available, in which case we throw
  // a RuntimeError.
  //
  // We trap instead of throwing RuntimeError to prevent infinite-looping in
  // Wasm EH code (because RuntimeError is considered as a foreign exception and
  // caught by 'catch_all'), but in case throwing RuntimeError is fine because
  // the module has not even been instantiated, even less running.
  if (runtimeInitialized) {
    ___trap();
  }
  /** @suppress {checkTypes} */
  var e = new WebAssembly.RuntimeError(what);

  // Throw the error whether or not MODULARIZE is set because abort is used
  // in code paths apart from instantiation where an exception is expected
  // to be thrown when abort is called.
  throw e;
}

function createExportWrapper(name, func, nargs) {
  assert(func);
  return (...args) => {
    assert(runtimeInitialized, `native function \`${name}\` called before runtime initialization`);
    // Only assert for too many arguments. Too few can be valid since the missing arguments will be zero filled.
    assert(args.length <= nargs, `native function \`${name}\` called with ${args.length} args but expects ${nargs}`);
    return func(...args);
  };
}

var wasmBinaryFile;

function findWasmBinary() {

  if (Module['locateFile']) {
    return locateFile('core.wasm');
  }

  // Use bundler-friendly `new URL(..., import.meta.url)` pattern; works in browsers too.
  return new URL('core.wasm', import.meta.url).href;

}

function getBinarySync(file) {
  if (file == wasmBinaryFile && wasmBinary) {
    return new Uint8Array(wasmBinary);
  }
  if (readBinary) {
    return readBinary(file);
  }
  // Throwing a plain string here, even though it not normally advisable since
  // this gets turning into an `abort` in instantiateArrayBuffer.
  throw 'both async and sync fetching of the wasm failed';
}

async function getWasmBinary(binaryFile) {
  // If we don't have the binary yet, load it asynchronously using readAsync.
  if (!wasmBinary) {
    // Fetch the binary using readAsync
    try {
      var response = await readAsync(binaryFile);
      return new Uint8Array(response);
    } catch {
      // Fall back to getBinarySync below;
    }
  }

  // Otherwise, getBinarySync should be able to get it synchronously
  return getBinarySync(binaryFile);
}

async function instantiateArrayBuffer(binaryFile, imports) {
  try {
    var binary = await getWasmBinary(binaryFile);
    var instance = await WebAssembly.instantiate(binary, imports);
    return instance;
  } catch (reason) {
    err(`failed to asynchronously prepare wasm: ${reason}`);

    // Warn on some common problems.
    if (isFileURI(binaryFile)) {
      err(`warning: Loading from a file URI (${binaryFile}) is not supported in most browsers. See https://emscripten.org/docs/getting_started/FAQ.html#how-do-i-run-a-local-webserver-for-testing-why-does-my-program-stall-in-downloading-or-preparing`);
    }
    abort(reason);
  }
}

async function instantiateAsync(binary, binaryFile, imports) {
  if (!binary
      // Avoid using instantiateStreaming() on Node.js since the `fetch()` API
      // does not support `file://` URLs.
      // See: https://github.com/emscripten-core/emscripten/pull/16917
      && !ENVIRONMENT_IS_NODE
     ) {
    try {
      var response = fetch(binaryFile, { credentials: 'same-origin' });
      var instantiationResult = await WebAssembly.instantiateStreaming(response, imports);
      return instantiationResult;
    } catch (reason) {
      // We expect the most common failure cause to be a bad MIME type for the binary,
      // in which case falling back to ArrayBuffer instantiation should work.
      err(`wasm streaming compile failed: ${reason}`);
      err('falling back to ArrayBuffer instantiation');
      // fall back of instantiateArrayBuffer below
    };
  }
  return instantiateArrayBuffer(binaryFile, imports);
}

function getWasmImports() {
  // instrumenting imports is used in asyncify in two ways: to add assertions
  // that check for proper import use, and for JSPI we use them to set up
  // the Promise API on the import side.
  Asyncify.instrumentWasmImports(wasmImports);
  // prepare imports
  var imports = {
    'env': wasmImports,
    'wasi_snapshot_preview1': wasmImports,
  };
  return imports;
}

// Create the wasm instance.
// Receives the wasm imports, returns the exports.
async function createWasm() {
  // Load the wasm module and create an instance of using native support in the JS engine.
  // handle a generated wasm instance, receiving its exports and
  // performing other necessary setup
  function receiveInstance(instance) {
    wasmExports = instance.exports;

    wasmExports = Asyncify.instrumentWasmExports(wasmExports);

    wasmExports = applySignatureConversions(wasmExports);

    assignWasmExports(wasmExports);

    updateMemoryViews();

    return wasmExports;
  }

  // Prefer streaming instantiation if available.
  // Async compilation can be confusing when an error on the page overwrites Module
  // (for example, if the order of elements is wrong, and the one defining Module is
  // later), so we save Module and check it later.
  var trueModule = Module;
  function receiveInstantiationResult(result) {
    // 'result' is a ResultObject object which has both the module and instance.
    // receiveInstance() will swap in the exports (to Module.asm) so they can be called
    assert(Module === trueModule, 'the Module object should not be replaced during async compilation - perhaps the order of HTML elements is wrong?');
    trueModule = null;
    // TODO: Due to Closure regression https://github.com/google/closure-compiler/issues/3193, the above line no longer optimizes out down to the following line.
    // When the regression is fixed, can restore the above PTHREADS-enabled path.
    return receiveInstance(result['instance']);
  }

  var info = getWasmImports();

  // User shell pages can write their own Module.instantiateWasm = function(imports, successCallback) callback
  // to manually instantiate the Wasm module themselves. This allows pages to
  // run the instantiation parallel to any other async startup actions they are
  // performing.
  // Also pthreads and wasm workers initialize the wasm instance through this
  // path.
  var instantiateWasm = Module['instantiateWasm'];
  if (instantiateWasm) {
    return new Promise((resolve) => {
      try {
        instantiateWasm(info, (inst) => resolve(receiveInstance(inst)));
      } catch(e) {
        err(`Module.instantiateWasm callback failed with error: ${e}`);
        throw e;
      }
    });
  }

  wasmBinaryFile ??= findWasmBinary();
  var result = await instantiateAsync(wasmBinary, wasmBinaryFile, info);
  var exports = receiveInstantiationResult(result);
  return exports;
}

// end include: preamble.js

// Begin JS library code


  class ExitStatus {
      name = 'ExitStatus';
      constructor(status) {
        this.message = `Program terminated with exit(${status})`;
        this.status = status;
      }
    }

  /** @type {!Int32Array} */
  var HEAP32;

  /** @type {!Int8Array} */
  var HEAP8;

  /** @type {!Uint32Array} */
  var HEAPU32;

  var callRuntimeCallbacks = (callbacks) => {
      while (callbacks.length > 0) {
        // Pass the module as the first argument.
        callbacks.shift()(Module);
      }
    };

  function ptrToString(ptr) {
      assert(typeof ptr === 'number', `ptrToString expects a number, got ${typeof ptr}`);
      // Convert to 64-bit unsigned value.  We need to use BigInt here since
      // Number cannot represent the full 64-bit range.
      if (ptr < 0) ptr = 2n**64n + BigInt(ptr);
      return '0x' + ptr.toString(16).padStart(16, '0');
    }

  var warnOnce = (text) => {
      warnOnce.shown ||= {};
      if (!warnOnce.shown[text]) {
        warnOnce.shown[text] = 1;
        if (ENVIRONMENT_IS_NODE) text = 'warning: ' + text;
        err(text);
      }
    };

  

  var INT53_MAX = 9007199254740992;
  
  var INT53_MIN = -9007199254740992;
  var bigintToI53Checked = (num) => (num < INT53_MIN || num > INT53_MAX) ? NaN : Number(num);
  
  var UTF8Decoder = globalThis.TextDecoder && new TextDecoder();
  
  
    /**
   * heapOrArray is either a regular array, or a JavaScript typed array view.
   * @param {number} idx
   * @param {number=} maxBytesToRead
   * @param {boolean=} ignoreNul
   * @return {number}
   */
  var findStringEnd = (heapOrArray, idx, maxBytesToRead, ignoreNul) => {
      var maxIdx = idx + maxBytesToRead;
      if (ignoreNul) return maxIdx;
      // TextDecoder needs to know the byte length in advance, it doesn't stop on
      // null terminator by itself.
      // As a tiny code save trick, compare idx against maxIdx using a negation,
      // so that maxBytesToRead=undefined/NaN means Infinity.
      while (heapOrArray[idx] && !(idx >= maxIdx)) ++idx;
      return idx;
    };
  
  
    /**
   * Given a pointer 'idx' to a null-terminated UTF8-encoded string in the given
   * array that contains uint8 values, returns a copy of that string as a
   * Javascript String object.
   * heapOrArray is either a regular array, or a JavaScript typed array view.
   * @param {number=} idx
   * @param {number=} maxBytesToRead
   * @param {boolean=} ignoreNul - If true, the function will not stop on a NUL character.
   * @return {string}
   */
  var UTF8ArrayToString = (heapOrArray, idx = 0, maxBytesToRead, ignoreNul) => {
  
      var endPtr = findStringEnd(heapOrArray, idx, maxBytesToRead, ignoreNul);
  
      // When using conditional TextDecoder, skip it for short strings as the overhead of the native call is not worth it.
      if (endPtr - idx > 16 && heapOrArray.buffer && UTF8Decoder) {
        return UTF8Decoder.decode(heapOrArray.subarray(idx, endPtr));
      }
      var str = '';
      while (idx < endPtr) {
        // For UTF8 byte structure, see:
        // http://en.wikipedia.org/wiki/UTF-8#Description
        // https://www.ietf.org/rfc/rfc2279.txt
        // https://tools.ietf.org/html/rfc3629
        var u0 = heapOrArray[idx++];
        if (!(u0 & 0x80)) { str += String.fromCharCode(u0); continue; }
        var u1 = heapOrArray[idx++] & 63;
        if ((u0 & 0xE0) == 0xC0) { str += String.fromCharCode(((u0 & 31) << 6) | u1); continue; }
        var u2 = heapOrArray[idx++] & 63;
        if ((u0 & 0xF0) == 0xE0) {
          u0 = ((u0 & 15) << 12) | (u1 << 6) | u2;
        } else {
          if ((u0 & 0xF8) != 0xF0) warnOnce(`Invalid UTF-8 leading byte ${ptrToString(u0)} encountered when deserializing a UTF-8 string in wasm memory to a JS string!`);
          u0 = ((u0 & 7) << 18) | (u1 << 12) | (u2 << 6) | (heapOrArray[idx++] & 63);
        }
  
        if (u0 < 0x10000) {
          str += String.fromCharCode(u0);
        } else {
          var ch = u0 - 0x10000;
          str += String.fromCharCode(0xD800 | (ch >> 10), 0xDC00 | (ch & 0x3FF));
        }
      }
      return str;
    };
  
  /** @type {!Uint8Array} */
  var HEAPU8;
  
    /**
   * Given a pointer 'ptr' to a null-terminated UTF8-encoded string in the
   * emscripten HEAP, returns a copy of that string as a Javascript String object.
   *
   * @param {number} ptr
   * @param {number=} maxBytesToRead - An optional length that specifies the
   *   maximum number of bytes to read. You can omit this parameter to scan the
   *   string until the first 0 byte. If maxBytesToRead is passed, and the string
   *   at [ptr, ptr+maxBytesToReadr[ contains a null byte in the middle, then the
   *   string will cut short at that byte index.
   * @param {boolean=} ignoreNul - If true, the function will not stop on a NUL character.
   * @return {string}
   */
  var UTF8ToString = (ptr, maxBytesToRead, ignoreNul) => {
      assert(typeof ptr == 'number', `UTF8ToString expects a number (got ${typeof ptr})`);
      return ptr ? UTF8ArrayToString(HEAPU8, ptr, maxBytesToRead, ignoreNul) : '';
    };
  function ___assert_fail(condition, filename, line, func) {
    condition = bigintToI53Checked(condition);
    filename = bigintToI53Checked(filename);
    func = bigintToI53Checked(func);
  
  return abort(`Assertion failed: ${UTF8ToString(condition)}, at: ` + [filename ? UTF8ToString(filename) : 'unknown filename', line, func ? UTF8ToString(func) : 'unknown function']);
  }

  /** not-@type {!BigUint64Array} */
  var HEAPU64;
  var syscallGetVarargP = () => {
      assert(SYSCALLS.varargs != undefined);
      var ret = Number(HEAPU64[((SYSCALLS.varargs)/8)]);
      SYSCALLS.varargs += 8;
      return ret;
    };
  
  var syscallGetVarargI = () => {
      assert(SYSCALLS.varargs != undefined);
      // the `+` prepended here is necessary to convince the JSCompiler that varargs is indeed a number.
      var ret = HEAP32[((+SYSCALLS.varargs)/4)];
      SYSCALLS.varargs += 4;
      return ret;
    };
  
  var PATH = {
  isAbs:(path) => path.charAt(0) === '/',
  splitPath:(filename) => {
        var splitPathRe = /^(\/?|)([\s\S]*?)((?:\.{1,2}|[^\/]+?|)(\.[^.\/]*|))(?:[\/]*)$/;
        return splitPathRe.exec(filename).slice(1);
      },
  normalizeArray:(parts, allowAboveRoot) => {
        // if the path tries to go above the root, `up` ends up > 0
        var up = 0;
        for (var i = parts.length - 1; i >= 0; i--) {
          var last = parts[i];
          if (last === '.') {
            parts.splice(i, 1);
          } else if (last === '..') {
            parts.splice(i, 1);
            up++;
          } else if (up) {
            parts.splice(i, 1);
            up--;
          }
        }
        // if the path is allowed to go above the root, restore leading ..s
        if (allowAboveRoot) {
          for (; up; up--) {
            parts.unshift('..');
          }
        }
        return parts;
      },
  normalize:(path) => {
        var isAbsolute = PATH.isAbs(path),
            trailingSlash = path.slice(-1) === '/';
        // Normalize the path
        path = PATH.normalizeArray(path.split('/').filter((p) => !!p), !isAbsolute).join('/');
        if (!path && !isAbsolute) {
          path = '.';
        }
        if (path && trailingSlash) {
          path += '/';
        }
        return (isAbsolute ? '/' : '') + path;
      },
  dirname:(path) => {
        var result = PATH.splitPath(path),
            root = result[0],
            dir = result[1];
        if (!root && !dir) {
          // No dirname whatsoever
          return '.';
        }
        if (dir) {
          // It has a dirname, strip trailing slash
          dir = dir.slice(0, -1);
        }
        return root + dir;
      },
  basename:(path) => path && path.match(/([^\/]+|\/)\/*$/)[1],
join:(...paths) => PATH.normalize(paths.join('/')),
join2:(l, r) => PATH.normalize(l + '/' + r),
};

var initRandomFill = () => {

    return (view) => (crypto.getRandomValues(view), 0);
  };
var randomFill = (view) => (randomFill = initRandomFill())(view);



var PATH_FS = {
resolve:(...args) => {
      var resolvedPath = '',
        resolvedAbsolute = false;
      for (var i = args.length - 1; i >= -1 && !resolvedAbsolute; i--) {
        var path = (i >= 0) ? args[i] : FS.cwd();
        // Skip empty and invalid entries
        if (typeof path != 'string') {
          throw new TypeError('Arguments to path.resolve must be strings');
        } else if (!path) {
          return ''; // an invalid portion invalidates the whole thing
        }
        resolvedPath = path + '/' + resolvedPath;
        resolvedAbsolute = PATH.isAbs(path);
      }
      // At this point the path should be resolved to a full absolute path, but
      // handle relative paths to be safe (might happen when process.cwd() fails)
      resolvedPath = PATH.normalizeArray(resolvedPath.split('/').filter((p) => !!p), !resolvedAbsolute).join('/');
      return ((resolvedAbsolute ? '/' : '') + resolvedPath) || '.';
    },
relative:(from, to) => {
      from = PATH_FS.resolve(from).slice(1);
      to = PATH_FS.resolve(to).slice(1);
      function trim(arr) {
        var start = 0;
        for (; start < arr.length; start++) {
          if (arr[start] !== '') break;
        }
        var end = arr.length - 1;
        for (; end >= 0; end--) {
          if (arr[end] !== '') break;
        }
        if (start > end) return [];
        return arr.slice(start, end - start + 1);
      }
      var fromParts = trim(from.split('/'));
      var toParts = trim(to.split('/'));
      var length = Math.min(fromParts.length, toParts.length);
      var samePartsLength = length;
      for (var i = 0; i < length; i++) {
        if (fromParts[i] !== toParts[i]) {
          samePartsLength = i;
          break;
        }
      }
      var outputParts = [];
      for (var i = samePartsLength; i < fromParts.length; i++) {
        outputParts.push('..');
      }
      outputParts = outputParts.concat(toParts.slice(samePartsLength));
      return outputParts.join('/');
    },
};



var FS_stdin_getChar_buffer = [];

var lengthBytesUTF8 = (str) => {
    var len = 0;
    for (var i = 0; i < str.length; ++i) {
      // Gotcha: charCodeAt returns a 16-bit word that is a UTF-16 encoded code
      // unit, not a Unicode code point of the character! So decode
      // UTF16->UTF32->UTF8.
      // See http://unicode.org/faq/utf_bom.html#utf16-3
      var c = str.charCodeAt(i); // possibly a lead surrogate
      if (c <= 0x7F) {
        len++;
      } else if (c <= 0x7FF) {
        len += 2;
      } else if (c >= 0xD800 && c <= 0xDFFF) {
        len += 4; ++i;
      } else {
        len += 3;
      }
    }
    return len;
  };

var stringToUTF8Array = (str, heap, outIdx, maxBytesToWrite) => {
    assert(typeof str === 'string', `stringToUTF8Array expects a string (got ${typeof str})`);
    // Parameter maxBytesToWrite is not optional. Negative values, 0, null,
    // undefined and false each don't write out any bytes.
    if (!(maxBytesToWrite > 0))
      return 0;

    var startIdx = outIdx;
    var endIdx = outIdx + maxBytesToWrite - 1; // -1 for string null terminator.
    for (var i = 0; i < str.length; ++i) {
      // For UTF8 byte structure, see http://en.wikipedia.org/wiki/UTF-8#Description
      // and https://www.ietf.org/rfc/rfc2279.txt
      // and https://tools.ietf.org/html/rfc3629
      var u = str.codePointAt(i);
      if (u <= 0x7F) {
        if (outIdx >= endIdx) break;
        heap[outIdx++] = u;
      } else if (u <= 0x7FF) {
        if (outIdx + 1 >= endIdx) break;
        heap[outIdx++] = 0xC0 | (u >> 6);
        heap[outIdx++] = 0x80 | (u & 63);
      } else if (u <= 0xFFFF) {
        if (outIdx + 2 >= endIdx) break;
        heap[outIdx++] = 0xE0 | (u >> 12);
        heap[outIdx++] = 0x80 | ((u >> 6) & 63);
        heap[outIdx++] = 0x80 | (u & 63);
      } else {
        if (outIdx + 3 >= endIdx) break;
        if (u > 0x10FFFF) warnOnce(`Invalid Unicode code point ${ptrToString(u)} encountered when serializing a JS string to a UTF-8 string in wasm memory! (Valid unicode code points should be in range 0-0x10FFFF).`);
        heap[outIdx++] = 0xF0 | (u >> 18);
        heap[outIdx++] = 0x80 | ((u >> 12) & 63);
        heap[outIdx++] = 0x80 | ((u >> 6) & 63);
        heap[outIdx++] = 0x80 | (u & 63);
        // Gotcha: if codePoint is over 0xFFFF, it is represented as a surrogate pair in UTF-16.
        // We need to manually skip over the second code unit for correct iteration.
        i++;
      }
    }
    // Null-terminate the pointer to the buffer.
    heap[outIdx] = 0;
    return outIdx - startIdx;
  };
/** @type {function(string, boolean=, number=)} */
  var intArrayFromString = (stringy, dontAddNull, length) => {
      var len = length > 0 ? length : lengthBytesUTF8(stringy)+1;
      var u8array = new Array(len);
      var numBytesWritten = stringToUTF8Array(stringy, u8array, 0, u8array.length);
      if (dontAddNull) u8array.length = numBytesWritten;
      return u8array;
    };
  var FS_stdin_getChar = () => {
      if (!FS_stdin_getChar_buffer.length) {
        var result = null;
        if (ENVIRONMENT_IS_NODE) {
          // we will read data by chunks of BUFSIZE
          var BUFSIZE = 256;
          var buf = Buffer.alloc(BUFSIZE);
          var bytesRead = 0;
  
          // For some reason we must suppress a closure warning here, even though
          // fd definitely exists on process.stdin, and is even the proper way to
          // get the fd of stdin,
          // https://github.com/nodejs/help/issues/2136#issuecomment-523649904
          // This started to happen after moving this logic out of library_tty.js,
          // so it is related to the surrounding code in some unclear manner.
          /** @suppress {missingProperties} */
          var fd = process.stdin.fd;
  
          try {
            bytesRead = fs.readSync(fd, buf, 0, BUFSIZE);
          } catch(e) {
            // Cross-platform differences: on Windows, reading EOF throws an
            // exception, but on other OSes, reading EOF returns 0. Uniformize
            // behavior by treating the EOF exception to return 0.
            if (e.toString().includes('EOF')) bytesRead = 0;
            else throw e;
          }
  
          if (bytesRead > 0) {
            result = buf.slice(0, bytesRead).toString('utf-8');
          }
        } else
        if (globalThis.window?.prompt) {
          // Browser.
          result = window.prompt('Input: ');  // returns null on cancel
          if (result !== null) {
            result += '\n';
          }
        } else
        {}
        if (!result) {
          return null;
        }
        FS_stdin_getChar_buffer = intArrayFromString(result, true);
      }
      return FS_stdin_getChar_buffer.shift();
    };
  var TTY = {
  ttys:[],
  init() {
        // https://github.com/emscripten-core/emscripten/pull/1555
        // if (ENVIRONMENT_IS_NODE) {
        //   // currently, FS.init does not distinguish if process.stdin is a file or TTY
        //   // device, it always assumes it's a TTY device. because of this, we're forcing
        //   // process.stdin to UTF8 encoding to at least make stdin reading compatible
        //   // with text files until FS.init can be refactored.
        //   process.stdin.setEncoding('utf8');
        // }
      },
  shutdown() {
        // https://github.com/emscripten-core/emscripten/pull/1555
        // if (ENVIRONMENT_IS_NODE) {
        //   // inolen: any idea as to why node -e 'process.stdin.read()' wouldn't exit immediately (with process.stdin being a tty)?
        //   // isaacs: because now it's reading from the stream, you've expressed interest in it, so that read() kicks off a _read() which creates a ReadReq operation
        //   // inolen: I thought read() in that case was a synchronous operation that just grabbed some amount of buffered data if it exists?
        //   // isaacs: it is. but it also triggers a _read() call, which calls readStart() on the handle
        //   // isaacs: do process.stdin.pause() and i'd think it'd probably close the pending call
        //   process.stdin.pause();
        // }
      },
  register(dev, ops) {
        TTY.ttys[dev] = { input: [], output: [], ops: ops };
        FS.registerDevice(dev, TTY.stream_ops);
      },
  stream_ops:{
  open(stream) {
          var tty = TTY.ttys[stream.node.rdev];
          if (!tty) {
            throw new FS.ErrnoError(43);
          }
          stream.tty = tty;
          stream.seekable = false;
        },
  close(stream) {
          // flush any pending line data
          stream.tty.ops.fsync(stream.tty);
        },
  fsync(stream) {
          stream.tty.ops.fsync(stream.tty);
        },
  read(stream, buffer, offset, length, pos /* ignored */) {
          if (!stream.tty || !stream.tty.ops.get_char) {
            throw new FS.ErrnoError(60);
          }
          var bytesRead = 0;
          for (var i = 0; i < length; i++) {
            var result;
            try {
              result = stream.tty.ops.get_char(stream.tty);
            } catch (e) {
              throw new FS.ErrnoError(29);
            }
            if (result === undefined && !bytesRead) {
              throw new FS.ErrnoError(6);
            }
            if (result === null || result === undefined) break;
            bytesRead++;
            buffer[offset+i] = result;
            // We currently only support canonical mode (ICANON), where
            // read(2) returns as soon as a line delimiter is read.
            if (result === 10) break;
          }
          if (bytesRead) {
            stream.node.atime = Date.now();
          }
          return bytesRead;
        },
  write(stream, buffer, offset, length, pos) {
          if (!stream.tty || !stream.tty.ops.put_char) {
            throw new FS.ErrnoError(60);
          }
          try {
            for (var i = 0; i < length; i++) {
              stream.tty.ops.put_char(stream.tty, buffer[offset+i]);
            }
          } catch (e) {
            throw new FS.ErrnoError(29);
          }
          if (length) {
            stream.node.mtime = stream.node.ctime = Date.now();
          }
          return i;
        },
  },
  default_tty_ops:{
  get_char(tty) {
          return FS_stdin_getChar();
        },
  put_char(tty, val) {
          if (val === null || val === 10) {
            out(UTF8ArrayToString(tty.output));
            tty.output = [];
          } else {
            if (val != 0) tty.output.push(val); // val == 0 would cut text output off in the middle.
          }
        },
  fsync(tty) {
          if (tty.output?.length > 0) {
            out(UTF8ArrayToString(tty.output));
            tty.output = [];
          }
        },
  ioctl_tcgets(tty) {
          // typical setting
          return {
            c_iflag: 25856,
            c_oflag: 5,
            c_cflag: 191,
            c_lflag: 35387,
            c_cc: [
              0x03, 0x1c, 0x7f, 0x15, 0x04, 0x00, 0x01, 0x00, 0x11, 0x13, 0x1a, 0x00,
              0x12, 0x0f, 0x17, 0x16, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
              0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            ]
          };
        },
  ioctl_tcsets(tty, optional_actions, data) {
          // currently just ignore
          return 0;
        },
  ioctl_tiocgwinsz(tty) {
          return [24, 80];
        },
  },
  default_tty1_ops:{
  put_char(tty, val) {
          if (val === null || val === 10) {
            err(UTF8ArrayToString(tty.output));
            tty.output = [];
          } else {
            if (val != 0) tty.output.push(val);
          }
        },
  fsync(tty) {
          if (tty.output?.length > 0) {
            err(UTF8ArrayToString(tty.output));
            tty.output = [];
          }
        },
  },
  };
  
  
  var zeroMemory = (ptr, size) => HEAPU8.fill(0, ptr, ptr + size);
  
  var alignMemory = (size, alignment) => {
      assert(alignment, 'alignment argument is required');
      return Math.ceil(size / alignment) * alignment;
    };
  var mmapAlloc = (size) => {
      size = alignMemory(size, 65536);
      var ptr = _emscripten_builtin_memalign(65536, size);
      if (ptr) zeroMemory(ptr, size);
      return ptr;
    };
  
  var MEMFS = {
  ops_table:null,
  mount(mount) {
        return MEMFS.createNode(null, '/', 16895, 0);
      },
  createNode(parent, name, mode, dev) {
        if (FS.isBlkdev(mode) || FS.isFIFO(mode)) {
          // not supported
          throw new FS.ErrnoError(63);
        }
        MEMFS.ops_table ||= {
          dir: {
            node: {
              getattr: MEMFS.node_ops.getattr,
              setattr: MEMFS.node_ops.setattr,
              lookup: MEMFS.node_ops.lookup,
              mknod: MEMFS.node_ops.mknod,
              rename: MEMFS.node_ops.rename,
              unlink: MEMFS.node_ops.unlink,
              rmdir: MEMFS.node_ops.rmdir,
              readdir: MEMFS.node_ops.readdir,
              symlink: MEMFS.node_ops.symlink
            },
            stream: {
              llseek: MEMFS.stream_ops.llseek
            }
          },
          file: {
            node: {
              getattr: MEMFS.node_ops.getattr,
              setattr: MEMFS.node_ops.setattr
            },
            stream: {
              llseek: MEMFS.stream_ops.llseek,
              read: MEMFS.stream_ops.read,
              write: MEMFS.stream_ops.write,
              mmap: MEMFS.stream_ops.mmap,
              msync: MEMFS.stream_ops.msync
            }
          },
          link: {
            node: {
              getattr: MEMFS.node_ops.getattr,
              setattr: MEMFS.node_ops.setattr,
              readlink: MEMFS.node_ops.readlink
            },
            stream: {}
          },
          chrdev: {
            node: {
              getattr: MEMFS.node_ops.getattr,
              setattr: MEMFS.node_ops.setattr
            },
            stream: FS.chrdev_stream_ops
          }
        };
        var node = FS.createNode(parent, name, mode, dev);
        if (FS.isDir(node.mode)) {
          node.node_ops = MEMFS.ops_table.dir.node;
          node.stream_ops = MEMFS.ops_table.dir.stream;
          node.contents = {};
        } else if (FS.isFile(node.mode)) {
          node.node_ops = MEMFS.ops_table.file.node;
          node.stream_ops = MEMFS.ops_table.file.stream;
          // The actual number of bytes used in the typed array, as opposed to
          // contents.length which gives the whole capacity.
          node.usedBytes = 0;
          // The byte data of the file is stored in a typed array.
          // Note: typed arrays are not resizable like normal JS arrays are, so
          // there is a small penalty involved for appending file writes that
          // continuously grow a file similar to std::vector capacity vs used.
          node.contents = MEMFS.emptyFileContents ??= new Uint8Array(0);
        } else if (FS.isLink(node.mode)) {
          node.node_ops = MEMFS.ops_table.link.node;
          node.stream_ops = MEMFS.ops_table.link.stream;
        } else if (FS.isChrdev(node.mode)) {
          node.node_ops = MEMFS.ops_table.chrdev.node;
          node.stream_ops = MEMFS.ops_table.chrdev.stream;
        }
        node.atime = node.mtime = node.ctime = Date.now();
        // add the new node to the parent
        if (parent) {
          parent.contents[name] = node;
          parent.atime = parent.mtime = parent.ctime = node.atime;
        }
        return node;
      },
  getFileDataAsTypedArray(node) {
        assert(FS.isFile(node.mode), 'getFileDataAsTypedArray called on non-file');
        return node.contents.subarray(0, node.usedBytes); // Make sure to not return excess unused bytes.
      },
  expandFileStorage(node, newCapacity) {
        var prevCapacity = node.contents.length;
        if (prevCapacity >= newCapacity) return; // No need to expand, the storage was already large enough.
        // Don't expand strictly to the given requested limit if it's only a very
        // small increase, but instead geometrically grow capacity.
        // For small filesizes (<1MB), perform size*2 geometric increase, but for
        // large sizes, do a much more conservative size*1.125 increase to avoid
        // overshooting the allocation cap by a very large margin.
        var CAPACITY_DOUBLING_MAX = 1024 * 1024;
        newCapacity = Math.max(newCapacity, (prevCapacity * (prevCapacity < CAPACITY_DOUBLING_MAX ? 2.0 : 1.125)) >>> 0);
        if (prevCapacity) newCapacity = Math.max(newCapacity, 256); // At minimum allocate 256b for each file when expanding.
        var oldContents = MEMFS.getFileDataAsTypedArray(node);
        node.contents = new Uint8Array(newCapacity); // Allocate new storage.
        node.contents.set(oldContents);
      },
  resizeFileStorage(node, newSize) {
        if (node.usedBytes == newSize) return;
        var oldContents = node.contents;
        node.contents = new Uint8Array(newSize); // Allocate new storage.
        node.contents.set(oldContents.subarray(0, Math.min(newSize, node.usedBytes))); // Copy old data over to the new storage.
        node.usedBytes = newSize;
      },
  node_ops:{
  getattr(node) {
          var attr = {};
          // device numbers reuse inode numbers.
          attr.dev = FS.isChrdev(node.mode) ? node.id : 1;
          attr.ino = node.id;
          attr.mode = node.mode;
          attr.nlink = 1;
          attr.uid = 0;
          attr.gid = 0;
          attr.rdev = node.rdev;
          if (FS.isDir(node.mode)) {
            attr.size = 4096;
          } else if (FS.isFile(node.mode)) {
            attr.size = node.usedBytes;
          } else if (FS.isLink(node.mode)) {
            attr.size = node.link.length;
          } else {
            attr.size = 0;
          }
          attr.atime = new Date(node.atime);
          attr.mtime = new Date(node.mtime);
          attr.ctime = new Date(node.ctime);
          // NOTE: In our implementation, st_blocks = Math.ceil(st_size/st_blksize),
          //       but this is not required by the standard.
          attr.blksize = 4096;
          attr.blocks = Math.ceil(attr.size / attr.blksize);
          return attr;
        },
  setattr(node, attr) {
          for (const key of ['mode', 'atime', 'mtime', 'ctime']) {
            if (attr[key] != null) {
              node[key] = attr[key];
            }
          }
          if (attr.size !== undefined) {
            MEMFS.resizeFileStorage(node, attr.size);
          }
        },
  lookup(parent, name) {
          throw new FS.ErrnoError(44);
        },
  mknod(parent, name, mode, dev) {
          return MEMFS.createNode(parent, name, mode, dev);
        },
  rename(old_node, new_dir, new_name) {
          var new_node;
          try {
            new_node = FS.lookupNode(new_dir, new_name);
          } catch (e) {}
          if (new_node) {
            if (FS.isDir(old_node.mode)) {
              // if we're overwriting a directory at new_name, make sure it's empty.
              for (var i in new_node.contents) {
                throw new FS.ErrnoError(55);
              }
            }
            FS.hashRemoveNode(new_node);
          }
          // do the internal rewiring
          delete old_node.parent.contents[old_node.name];
          new_dir.contents[new_name] = old_node;
          old_node.name = new_name;
          new_dir.ctime = new_dir.mtime = old_node.parent.ctime = old_node.parent.mtime = Date.now();
        },
  unlink(parent, name) {
          delete parent.contents[name];
          parent.ctime = parent.mtime = Date.now();
        },
  rmdir(parent, name) {
          var node = FS.lookupNode(parent, name);
          for (var i in node.contents) {
            throw new FS.ErrnoError(55);
          }
          delete parent.contents[name];
          parent.ctime = parent.mtime = Date.now();
        },
  readdir(node) {
          return ['.', '..', ...Object.keys(node.contents)];
        },
  symlink(parent, newname, oldpath) {
          var node = MEMFS.createNode(parent, newname, 0o777 | 40960, 0);
          node.link = oldpath;
          return node;
        },
  readlink(node) {
          if (!FS.isLink(node.mode)) {
            throw new FS.ErrnoError(28);
          }
          return node.link;
        },
  },
  stream_ops:{
  read(stream, buffer, offset, length, position) {
          var contents = stream.node.contents;
          if (position >= stream.node.usedBytes) return 0;
          var size = Math.min(stream.node.usedBytes - position, length);
          assert(size >= 0);
          buffer.set(contents.subarray(position, position + size), offset);
          return size;
        },
  write(stream, buffer, offset, length, position, canOwn) {
          assert(buffer.subarray, 'FS.write expects a TypedArray');
          // If the buffer is located in main memory (HEAP), and if
          // memory can grow, we can't hold on to references of the
          // memory buffer, as they may get invalidated. That means we
          // need to copy its contents.
          if (buffer.buffer === HEAP8.buffer) {
            canOwn = false;
          }
  
          if (!length) return 0;
          var node = stream.node;
          node.mtime = node.ctime = Date.now();
  
          if (canOwn) {
            assert(!position, 'canOwn must imply no weird position inside the file');
            node.contents = buffer.subarray(offset, offset + length);
            node.usedBytes = length;
          } else if (!node.usedBytes && !position) { // If this is a simple first write to an empty file, do a fast set since we don't need to care about old data.
            node.contents = buffer.slice(offset, offset + length);
            node.usedBytes = length;
          } else {
            MEMFS.expandFileStorage(node, position+length);
            // Use typed array write which is available.
            node.contents.set(buffer.subarray(offset, offset + length), position);
            node.usedBytes = Math.max(node.usedBytes, position + length);
          }
          return length;
        },
  llseek(stream, offset, whence) {
          var position = offset;
          if (whence === 1) {
            position += stream.position;
          } else if (whence === 2) {
            if (FS.isFile(stream.node.mode)) {
              position += stream.node.usedBytes;
            }
          }
          if (position < 0) {
            throw new FS.ErrnoError(28);
          }
          return position;
        },
  mmap(stream, length, position, prot, flags) {
          if (!FS.isFile(stream.node.mode)) {
            throw new FS.ErrnoError(43);
          }
          var ptr;
          var allocated;
          var contents = stream.node.contents;
          // Only make a new copy when MAP_PRIVATE is specified.
          if (!(flags & 2) && contents.buffer === HEAP8.buffer) {
            // We can't emulate MAP_SHARED when the file is not backed by the
            // buffer we're mapping to (e.g. the HEAP buffer).
            allocated = false;
            ptr = contents.byteOffset;
          } else {
            allocated = true;
            ptr = mmapAlloc(length);
            if (!ptr) {
              throw new FS.ErrnoError(48);
            }
            if (contents) {
              // Try to avoid unnecessary slices.
              if (position > 0 || position + length < contents.length) {
                if (contents.subarray) {
                  contents = contents.subarray(position, position + length);
                } else {
                  contents = Array.prototype.slice.call(contents, position, position + length);
                }
              }
              HEAP8.set(contents, ptr);
            }
          }
          return { ptr, allocated };
        },
  msync(stream, buffer, offset, length, mmapFlags) {
          MEMFS.stream_ops.write(stream, buffer, 0, length, offset, false);
          // should we check if bytesWritten and length are the same?
          return 0;
        },
  },
  };
  
  var FS_modeStringToFlags = (str) => {
      if (typeof str != 'string') return str;
      var flagModes = {
        'r': 0,
        'r+': 2,
        'w': 512 | 64 | 1,
        'w+': 512 | 64 | 2,
        'a': 1024 | 64 | 1,
        'a+': 1024 | 64 | 2,
      };
      var flags = flagModes[str];
      if (typeof flags == 'undefined') {
        throw new Error(`Unknown file open mode: ${str}`);
      }
      return flags;
    };
  
  var FS_fileDataToTypedArray = (data) => {
      if (typeof data == 'string') {
        data = intArrayFromString(data, true);
      }
      if (!data.subarray) {
        data = new Uint8Array(data);
      }
      return data;
    };
  
  var FS_getMode = (canRead, canWrite) => {
      var mode = 0;
      if (canRead) mode |= 292 | 73;
      if (canWrite) mode |= 146;
      return mode;
    };
  
  
  
  
  var strError = (errno) => UTF8ToString(_strerror(errno));
  
  var ERRNO_CODES = {
      'EPERM': 63,
      'ENOENT': 44,
      'ESRCH': 71,
      'EINTR': 27,
      'EIO': 29,
      'ENXIO': 60,
      'E2BIG': 1,
      'ENOEXEC': 45,
      'EBADF': 8,
      'ECHILD': 12,
      'EAGAIN': 6,
      'EWOULDBLOCK': 6,
      'ENOMEM': 48,
      'EACCES': 2,
      'EFAULT': 21,
      'ENOTBLK': 105,
      'EBUSY': 10,
      'EEXIST': 20,
      'EXDEV': 75,
      'ENODEV': 43,
      'ENOTDIR': 54,
      'EISDIR': 31,
      'EINVAL': 28,
      'ENFILE': 41,
      'EMFILE': 33,
      'ENOTTY': 59,
      'ETXTBSY': 74,
      'EFBIG': 22,
      'ENOSPC': 51,
      'ESPIPE': 70,
      'EROFS': 69,
      'EMLINK': 34,
      'EPIPE': 64,
      'EDOM': 18,
      'ERANGE': 68,
      'ENOMSG': 49,
      'EIDRM': 24,
      'ECHRNG': 106,
      'EL2NSYNC': 156,
      'EL3HLT': 107,
      'EL3RST': 108,
      'ELNRNG': 109,
      'EUNATCH': 110,
      'ENOCSI': 111,
      'EL2HLT': 112,
      'EDEADLK': 16,
      'ENOLCK': 46,
      'EBADE': 113,
      'EBADR': 114,
      'EXFULL': 115,
      'ENOANO': 104,
      'EBADRQC': 103,
      'EBADSLT': 102,
      'EDEADLOCK': 16,
      'EBFONT': 101,
      'ENOSTR': 100,
      'ENODATA': 116,
      'ETIME': 117,
      'ENOSR': 118,
      'ENONET': 119,
      'ENOPKG': 120,
      'EREMOTE': 121,
      'ENOLINK': 47,
      'EADV': 122,
      'ESRMNT': 123,
      'ECOMM': 124,
      'EPROTO': 65,
      'EMULTIHOP': 36,
      'EDOTDOT': 125,
      'EBADMSG': 9,
      'ENOTUNIQ': 126,
      'EBADFD': 127,
      'EREMCHG': 128,
      'ELIBACC': 129,
      'ELIBBAD': 130,
      'ELIBSCN': 131,
      'ELIBMAX': 132,
      'ELIBEXEC': 133,
      'ENOSYS': 52,
      'ENOTEMPTY': 55,
      'ENAMETOOLONG': 37,
      'ELOOP': 32,
      'EOPNOTSUPP': 138,
      'EPFNOSUPPORT': 139,
      'ECONNRESET': 15,
      'ENOBUFS': 42,
      'EAFNOSUPPORT': 5,
      'EPROTOTYPE': 67,
      'ENOTSOCK': 57,
      'ENOPROTOOPT': 50,
      'ESHUTDOWN': 140,
      'ECONNREFUSED': 14,
      'EADDRINUSE': 3,
      'ECONNABORTED': 13,
      'ENETUNREACH': 40,
      'ENETDOWN': 38,
      'ETIMEDOUT': 73,
      'EHOSTDOWN': 142,
      'EHOSTUNREACH': 23,
      'EINPROGRESS': 26,
      'EALREADY': 7,
      'EDESTADDRREQ': 17,
      'EMSGSIZE': 35,
      'EPROTONOSUPPORT': 66,
      'ESOCKTNOSUPPORT': 137,
      'EADDRNOTAVAIL': 4,
      'ENETRESET': 39,
      'EISCONN': 30,
      'ENOTCONN': 53,
      'ETOOMANYREFS': 141,
      'EUSERS': 136,
      'EDQUOT': 19,
      'ESTALE': 72,
      'ENOTSUP': 138,
      'ENOMEDIUM': 148,
      'EILSEQ': 25,
      'EOVERFLOW': 61,
      'ECANCELED': 11,
      'ENOTRECOVERABLE': 56,
      'EOWNERDEAD': 62,
      'ESTRPIPE': 135,
    };
  
  var asyncLoad = async (url) => {
      var arrayBuffer = await readAsync(url);
      assert(arrayBuffer, `Loading data file "${url}" failed (no arrayBuffer).`);
      return new Uint8Array(arrayBuffer);
    };
  
  
  var FS_createDataFile = (...args) => FS.createDataFile(...args);
  
  var getUniqueRunDependency = (id) => {
      var orig = id;
      while (1) {
        if (!runDependencyTracking[id]) return id;
        id = orig + Math.random();
      }
    };
  
  var dependenciesPromise = null;
  var resolveRunDependencies = async () => dependenciesPromise;
  var runDependencies = 0;
  
  
  var dependenciesPromiseResolve = null;
  
  var runDependencyTracking = {
  };
  
  var runDependencyWatcher = null;
  var removeRunDependency = (id) => {
      runDependencies--;
  
      assert(id, 'removeRunDependency requires an ID');
      assert(runDependencyTracking[id]);
      delete runDependencyTracking[id];
      if (!runDependencies) {
        if (runDependencyWatcher !== null) {
          clearInterval(runDependencyWatcher);
          runDependencyWatcher = null;
        }
        dependenciesPromiseResolve();
      }
    };
  
  
  
  
  var addRunDependency = (id) => {
      if (!runDependencies) {
        dependenciesPromise = new Promise((resolve) => dependenciesPromiseResolve = resolve);
      }
      runDependencies++;
  
      assert(id, 'addRunDependency requires an ID')
      assert(!runDependencyTracking[id]);
      runDependencyTracking[id] = 1;
      if (!runDependencyWatcher && globalThis.setInterval) {
        // Check for missing dependencies every few seconds
        runDependencyWatcher = setInterval(() => {
          if (ABORT) {
            clearInterval(runDependencyWatcher);
            runDependencyWatcher = null;
            return;
          }
          var shown = false;
          for (var dep in runDependencyTracking) {
            if (!shown) {
              shown = true;
              err('still waiting on run dependencies:');
            }
            err(`dependency: ${dep}`);
          }
          if (shown) {
            err('(end of list)');
          }
        }, 10000);
        // Prevent this timer from keeping the runtime alive if nothing
        // else is.
        runDependencyWatcher.unref?.()
      }
    };
  
  
  var preloadPlugins = [];
  var FS_handledByPreloadPlugin = async (byteArray, fullname) => {
      // Ensure plugins are ready.
      if (typeof Browser != 'undefined') Browser.init();
  
      for (var plugin of preloadPlugins) {
        if (plugin['canHandle'](fullname)) {
          assert(plugin['handle'].constructor.name === 'AsyncFunction', 'Filesystem plugin handlers must be async functions (See #24914)')
          return plugin['handle'](byteArray, fullname);
        }
      }
      // If no plugin handled this file then return the original/unmodified
      // byteArray.
      return byteArray;
    };
  var FS_preloadFile = async (parent, name, url, canRead, canWrite, dontCreateFile, canOwn, preFinish) => {
      // TODO we should allow people to just pass in a complete filename instead
      // of parent and name being that we just join them anyways
      var fullname = name ? PATH_FS.resolve(PATH.join2(parent, name)) : parent;
      var dep = getUniqueRunDependency(`cp ${fullname}`); // might have several active requests for the same fullname
      addRunDependency(dep);
  
      try {
        var byteArray = url;
        if (typeof url == 'string') {
          byteArray = await asyncLoad(url);
        }
  
        byteArray = await FS_handledByPreloadPlugin(byteArray, fullname);
        preFinish?.();
        if (!dontCreateFile) {
          FS_createDataFile(parent, name, byteArray, canRead, canWrite, canOwn);
        }
      } finally {
        removeRunDependency(dep);
      }
    };
  var FS_createPreloadedFile = (parent, name, url, canRead, canWrite, onload, onerror, dontCreateFile, canOwn, preFinish) => {
      FS_preloadFile(parent, name, url, canRead, canWrite, dontCreateFile, canOwn, preFinish).then(onload).catch(onerror);
    };
  
  var FS = {
  root:null,
  mounts:[],
  devices:{
  },
  streams:[],
  nextInode:1,
  nameTable:null,
  currentPath:"/",
  initialized:false,
  ignorePermissions:true,
  filesystems:null,
  syncFSRequests:0,
  ErrnoError:class extends Error {
        name = 'ErrnoError';
        // We set the `name` property to be able to identify `FS.ErrnoError`
        // - the `name` is a standard ECMA-262 property of error objects. Kind of good to have it anyway.
        // - when using PROXYFS, an error can come from an underlying FS
        // as different FS objects have their own FS.ErrnoError each,
        // the test `err instanceof FS.ErrnoError` won't detect an error coming from another filesystem, causing bugs.
        // we'll use the reliable test `err.name == "ErrnoError"` instead
        constructor(errno) {
          super(runtimeInitialized ? strError(errno) : '');
          this.errno = errno;
          for (var key in ERRNO_CODES) {
            if (ERRNO_CODES[key] === errno) {
              this.code = key;
              break;
            }
          }
        }
      },
  FSStream:class {
        shared = {};
        get object() {
          return this.node;
        }
        set object(val) {
          this.node = val;
        }
        get isRead() {
          return (this.flags & 2097155) !== 1;
        }
        get isWrite() {
          return (this.flags & 2097155) !== 0;
        }
        get isAppend() {
          return (this.flags & 1024);
        }
        get flags() {
          return this.shared.flags;
        }
        set flags(val) {
          this.shared.flags = val;
        }
        get position() {
          return this.shared.position;
        }
        set position(val) {
          this.shared.position = val;
        }
      },
  FSNode:class {
        node_ops = {};
        stream_ops = {};
        readMode = 292 | 73;
        writeMode = 146;
        mounted = null;
        constructor(parent, name, mode, rdev) {
          if (!parent) {
            parent = this;  // root node sets parent to itself
          }
          this.parent = parent;
          this.mount = parent.mount;
          this.id = FS.nextInode++;
          this.name = name;
          this.mode = mode;
          this.rdev = rdev;
          this.atime = this.mtime = this.ctime = Date.now();
        }
        get read() {
          return (this.mode & this.readMode) === this.readMode;
        }
        set read(val) {
          val ? this.mode |= this.readMode : this.mode &= ~this.readMode;
        }
        get write() {
          return (this.mode & this.writeMode) === this.writeMode;
        }
        set write(val) {
          val ? this.mode |= this.writeMode : this.mode &= ~this.writeMode;
        }
        get isFolder() {
          return FS.isDir(this.mode);
        }
        get isDevice() {
          return FS.isChrdev(this.mode);
        }
        // The per-inode readiness wait-queue. The node carries a Set of listener
        // entries {cb}; producers (SOCKFS, PIPEFS) call notifyListeners on a
        // readiness transition, and poll()/epoll consume it. It lives on the node
        // (not the fd) so dup'd fds share one queue. Only nodes that derive real
        // readiness (sockets, pipes, and an epoll's own node) ever use this -
        // always-ready types (regular files, ttys) never register or notify.
        addListener(cb, exclusive = false) {
          var entry = {cb, exclusive};
          var listeners = (this.listeners ??= new Set());
          listeners.add(entry);
          return {listeners, entry};
        }
        notifyListeners(flags) {
          // Iterates the set without copying, which is safe ONLY under a
          // load-bearing contract that every internal listener must honour:
          //   1. A listener must not run user code synchronously (a poll waiter only
          //      resolves a Promise; an epoll registration only re-lists +
          //      re-notifies; the epoll callback only schedules a tick). User code
          //      runs on a later tick, never inside this loop.
          //   2. A listener may delete entries only from ITS OWN waiter, never from
          //      a sibling node's set that may be mid-iteration. (Deleting an entry
          //      of the set being iterated here is fine - a Set tolerates removal of
          //      a not-yet-visited entry mid-iteration; mutating a *different* node's
          //      set is fine because that set is not being iterated.)
          // Violating either gives silently skipped wakeups that are near-impossible
          // to reproduce. Any new producer/listener must preserve it.
          if (!this.listeners) return;
          // Fire every non-exclusive listener. Among EPOLLEXCLUSIVE registrations
          // (one fd watched by several epolls) wake only one, rotating round-robin
          // per node, to avoid a thundering herd. (Only epoll registrations are ever
          // exclusive; poll waiters and a node's own consumers are not.)
          var excl;
          for (var entry of this.listeners) {
            if (entry.exclusive) (excl ||= []).push(entry);
            else entry.cb(flags);
          }
          if (excl) {
            var i = (this.exclTurn || 0) % excl.length;
            this.exclTurn = i + 1;
            excl[i].cb(flags);
          }
        }
      },
  lookupPath(path, opts = {}) {
        if (!path) {
          throw new FS.ErrnoError(44);
        }
        opts.follow_mount ??= true
  
        if (!PATH.isAbs(path)) {
          path = FS.cwd() + '/' + path;
        }
  
        // limit max consecutive symlinks to SYMLOOP_MAX.
        linkloop: for (var nlinks = 0; nlinks < 40; nlinks++) {
          // split the absolute path
          var parts = path.split('/').filter((p) => !!p);
  
          // start at the root
          var current = FS.root;
          var current_path = '/';
  
          for (var i = 0; i < parts.length; i++) {
            var islast = (i === parts.length-1);
            if (islast && opts.parent) {
              // stop resolving
              break;
            }
  
            if (parts[i] === '.') {
              continue;
            }
  
            if (parts[i] === '..') {
              current_path = PATH.dirname(current_path);
              if (FS.isRoot(current)) {
                path = current_path + '/' + parts.slice(i + 1).join('/');
                // We're making progress here, don't let many consecutive ..'s
                // lead to ELOOP
                nlinks--;
                continue linkloop;
              } else {
                current = current.parent;
              }
              continue;
            }
  
            current_path = PATH.join2(current_path, parts[i]);
            try {
              current = FS.lookupNode(current, parts[i]);
            } catch (e) {
              // if noent_okay is true, suppress a ENOENT in the last component
              // and return an object with an undefined node. This is needed for
              // resolving symlinks in the path when creating a file.
              if ((e?.errno === 44) && islast && opts.noent_okay) {
                return { path: current_path };
              }
              throw e;
            }
  
            // jump to the mount's root node if this is a mountpoint
            if (FS.isMountpoint(current) && (!islast || opts.follow_mount)) {
              current = current.mounted.root;
            }
  
            // by default, lookupPath will not follow a symlink if it is the final path component.
            // setting opts.follow = true will override this behavior.
            if (FS.isLink(current.mode) && (!islast || opts.follow)) {
              if (!current.node_ops.readlink) {
                throw new FS.ErrnoError(52);
              }
              var link = current.node_ops.readlink(current);
              if (!PATH.isAbs(link)) {
                link = PATH.dirname(current_path) + '/' + link;
              }
              path = link + '/' + parts.slice(i + 1).join('/');
              continue linkloop;
            }
          }
          return { path: current_path, node: current };
        }
        throw new FS.ErrnoError(32);
      },
  getPath(node) {
        var path;
        while (true) {
          if (FS.isRoot(node)) {
            var mount = node.mount.mountpoint;
            if (!path) return mount;
            return mount[mount.length-1] !== '/' ? `${mount}/${path}` : mount + path;
          }
          path = path ? `${node.name}/${path}` : node.name;
          node = node.parent;
        }
      },
  hashName(parentid, name) {
        var hash = 0;
  
        for (var i = 0; i < name.length; i++) {
          hash = ((hash << 5) - hash + name.charCodeAt(i)) | 0;
        }
        return ((parentid + hash) >>> 0) % FS.nameTable.length;
      },
  hashAddNode(node) {
        var hash = FS.hashName(node.parent.id, node.name);
        node.name_next = FS.nameTable[hash];
        FS.nameTable[hash] = node;
      },
  hashRemoveNode(node) {
        var hash = FS.hashName(node.parent.id, node.name);
        if (FS.nameTable[hash] === node) {
          FS.nameTable[hash] = node.name_next;
        } else {
          var current = FS.nameTable[hash];
          while (current) {
            if (current.name_next === node) {
              current.name_next = node.name_next;
              break;
            }
            current = current.name_next;
          }
        }
      },
  lookupNode(parent, name) {
        var errCode = FS.mayLookup(parent);
        if (errCode) {
          throw new FS.ErrnoError(errCode);
        }
        var hash = FS.hashName(parent.id, name);
        for (var node = FS.nameTable[hash]; node; node = node.name_next) {
          var nodeName = node.name;
          if (node.parent.id === parent.id && nodeName === name) {
            return node;
          }
        }
        // if we failed to find it in the cache, call into the VFS
        return FS.lookup(parent, name);
      },
  createNode(parent, name, mode, rdev) {
        assert(typeof parent == 'object')
        var node = new FS.FSNode(parent, name, mode, rdev);
  
        FS.hashAddNode(node);
  
        return node;
      },
  destroyNode(node) {
        FS.hashRemoveNode(node);
      },
  isRoot(node) {
        return node === node.parent;
      },
  isMountpoint(node) {
        return !!node.mounted;
      },
  isFile(mode) {
        return (mode & 61440) === 32768;
      },
  isDir(mode) {
        return (mode & 61440) === 16384;
      },
  isLink(mode) {
        return (mode & 61440) === 40960;
      },
  isChrdev(mode) {
        return (mode & 61440) === 8192;
      },
  isBlkdev(mode) {
        return (mode & 61440) === 24576;
      },
  isFIFO(mode) {
        return (mode & 61440) === 4096;
      },
  isSocket(mode) {
        return (mode & 49152) === 49152;
      },
  flagsToPermissionString(flag) {
        var perms = ['r', 'w', 'rw'][flag & 3];
        if ((flag & 512)) {
          perms += 'w';
        }
        return perms;
      },
  nodePermissions(node, perms) {
        if (FS.ignorePermissions) {
          return 0;
        }
        // return 0 if any user, group or owner bits are set.
        if (perms.includes('r') && !(node.mode & 292)) {
          return 2;
        }
        if (perms.includes('w') && !(node.mode & 146)) {
          return 2;
        }
        if (perms.includes('x') && !(node.mode & 73)) {
          return 2;
        }
        return 0;
      },
  mayLookup(dir) {
        if (!FS.isDir(dir.mode)) return 54;
        var errCode = FS.nodePermissions(dir, 'x');
        if (errCode) return errCode;
        if (!dir.node_ops.lookup) return 2;
        return 0;
      },
  mayCreate(dir, name) {
        if (!FS.isDir(dir.mode)) {
          return 54;
        }
        try {
          var node = FS.lookupNode(dir, name);
          return 20;
        } catch (e) {
        }
        return FS.nodePermissions(dir, 'wx');
      },
  mayDelete(dir, name, isdir) {
        var node;
        try {
          node = FS.lookupNode(dir, name);
        } catch (e) {
          return e.errno;
        }
        var errCode = FS.nodePermissions(dir, 'wx');
        if (errCode) {
          return errCode;
        }
        if (isdir) {
          if (!FS.isDir(node.mode)) {
            return 54;
          }
          if (FS.isRoot(node) || FS.getPath(node) === FS.cwd()) {
            return 10;
          }
        } else if (FS.isDir(node.mode)) {
          return 31;
        }
        return 0;
      },
  mayOpen(node, flags) {
        if (!node) {
          return 44;
        }
        if (FS.isLink(node.mode)) {
          return 32;
        }
        var mode = FS.flagsToPermissionString(flags);
        if (FS.isDir(node.mode)) {
          // opening for write
          // TODO: check for O_SEARCH? (== search for dir only)
          if (mode !== 'r' || (flags & (512 | 64))) {
            return 31;
          }
        }
        return FS.nodePermissions(node, mode);
      },
  checkOpExists(op, err) {
        if (!op) {
          throw new FS.ErrnoError(err);
        }
        return op;
      },
  MAX_OPEN_FDS:4096,
  nextfd() {
        for (var fd = 0; fd <= FS.MAX_OPEN_FDS; fd++) {
          if (!FS.streams[fd]) {
            return fd;
          }
        }
        throw new FS.ErrnoError(33);
      },
  getStreamChecked(fd) {
        var stream = FS.getStream(fd);
        if (!stream) {
          throw new FS.ErrnoError(8);
        }
        return stream;
      },
  getStream:(fd) => FS.streams[fd],
  createStream(stream, fd = -1) {
        assert(fd >= -1);
  
        // clone it, so we can return an instance of FSStream
        stream = Object.assign(new FS.FSStream(), stream);
        if (fd == -1) {
          fd = FS.nextfd();
        }
        stream.fd = fd;
        FS.streams[fd] = stream;
        return stream;
      },
  closeStream(fd) {
        FS.streams[fd] = null;
      },
  dupStream(origStream, fd = -1) {
        var stream = FS.createStream(origStream, fd);
        stream.stream_ops?.dup?.(stream);
        return stream;
      },
  doSetAttr(stream, node, attr) {
        var setattr = stream?.stream_ops.setattr;
        var arg = setattr ? stream : node;
        setattr ??= node.node_ops.setattr;
        FS.checkOpExists(setattr, 63)
        try {
          setattr(arg, attr);
        } catch (e) {
          if (e instanceof RangeError) {
            throw new FS.ErrnoError(22);
          }
          throw e;
        }
      },
  chrdev_stream_ops:{
  open(stream) {
          var device = FS.getDevice(stream.node.rdev);
          // override node's stream ops with the device's
          stream.stream_ops = device.stream_ops;
          // forward the open call
          stream.stream_ops.open?.(stream);
        },
  llseek() {
          throw new FS.ErrnoError(70);
        },
  },
  major:(dev) => ((dev) >> 8),
  minor:(dev) => ((dev) & 0xff),
  makedev:(ma, mi) => ((ma) << 8 | (mi)),
  registerDevice(dev, ops) {
        FS.devices[dev] = { stream_ops: ops };
      },
  getDevice:(dev) => FS.devices[dev],
  getMounts(mount) {
        var mounts = [];
        var check = [mount];
  
        while (check.length) {
          var m = check.pop();
  
          mounts.push(m);
  
          check.push(...m.mounts);
        }
  
        return mounts;
      },
  syncfs(populate, callback) {
        if (typeof populate == 'function') {
          callback = populate;
          populate = false;
        }
  
        FS.syncFSRequests++;
  
        if (FS.syncFSRequests > 1) {
          err(`warning: ${FS.syncFSRequests} FS.syncfs operations in flight at once, probably just doing extra work`);
        }
  
        var mounts = FS.getMounts(FS.root.mount);
        var completed = 0;
  
        function doCallback(errCode) {
          assert(FS.syncFSRequests > 0);
          FS.syncFSRequests--;
          return callback(errCode);
        }
  
        function done(errCode) {
          if (errCode) {
            if (!done.errored) {
              done.errored = true;
              return doCallback(errCode);
            }
            return;
          }
          if (++completed >= mounts.length) {
            doCallback(null);
          }
        };
  
        // sync all mounts
        for (var mount of mounts) {
          if (mount.type.syncfs) {
            mount.type.syncfs(mount, populate, done);
          } else {
            done(null);
          }
        }
      },
  mount(type, opts, mountpoint) {
        if (typeof type == 'string') {
          // The filesystem was not included, and instead we have an error
          // message stored in the variable.
          throw type;
        }
        var root = mountpoint === '/';
        var pseudo = !mountpoint;
        var node;
  
        if (root && FS.root) {
          throw new FS.ErrnoError(10);
        } else if (!root && !pseudo) {
          var lookup = FS.lookupPath(mountpoint, { follow_mount: false });
  
          mountpoint = lookup.path;  // use the absolute path
          node = lookup.node;
  
          if (FS.isMountpoint(node)) {
            throw new FS.ErrnoError(10);
          }
  
          if (!FS.isDir(node.mode)) {
            throw new FS.ErrnoError(54);
          }
        }
  
        var mount = {
          type,
          opts,
          mountpoint,
          mounts: []
        };
  
        // create a root node for the fs
        var mountRoot = type.mount(mount);
        mountRoot.mount = mount;
        mount.root = mountRoot;
  
        if (root) {
          FS.root = mountRoot;
        } else if (node) {
          // set as a mountpoint
          node.mounted = mount;
  
          // add the new mount to the current mount's children
          if (node.mount) {
            node.mount.mounts.push(mount);
          }
        }
  
        return mountRoot;
      },
  unmount(mountpoint) {
        var lookup = FS.lookupPath(mountpoint, { follow_mount: false });
  
        if (!FS.isMountpoint(lookup.node)) {
          throw new FS.ErrnoError(28);
        }
  
        // destroy the nodes for this mount, and all its child mounts
        var node = lookup.node;
        var mount = node.mounted;
        var mounts = FS.getMounts(mount);
  
        for (var [hash, current] of Object.entries(FS.nameTable)) {
          while (current) {
            var next = current.name_next;
  
            if (mounts.includes(current.mount)) {
              FS.destroyNode(current);
            }
  
            current = next;
          }
        }
  
        // no longer a mountpoint
        node.mounted = null;
  
        // remove this mount from the child mounts
        var idx = node.mount.mounts.indexOf(mount);
        assert(idx !== -1);
        node.mount.mounts.splice(idx, 1);
      },
  lookup(parent, name) {
        return parent.node_ops.lookup(parent, name);
      },
  mknod(path, mode, dev) {
        var lookup = FS.lookupPath(path, { parent: true });
        var parent = lookup.node;
        var name = PATH.basename(path);
        if (!name) {
          throw new FS.ErrnoError(28);
        }
        if (name === '.' || name === '..') {
          throw new FS.ErrnoError(20);
        }
        var errCode = FS.mayCreate(parent, name);
        if (errCode) {
          throw new FS.ErrnoError(errCode);
        }
        if (!parent.node_ops.mknod) {
          throw new FS.ErrnoError(63);
        }
        return parent.node_ops.mknod(parent, name, mode, dev);
      },
  statfs(path) {
        return FS.statfsNode(FS.lookupPath(path, {follow: true}).node);
      },
  statfsStream(stream) {
        // We keep a separate statfsStream function because noderawfs overrides
        // it. In noderawfs, stream.node is sometimes null. Instead, we need to
        // look at stream.path.
        return FS.statfsNode(stream.node);
      },
  statfsNode(node) {
        // NOTE: None of the defaults here are true. We're just returning safe and
        //       sane values. Currently nodefs and rawfs replace these defaults,
        //       other file systems leave them alone.
        var rtn = {
          bsize: 4096,
          frsize: 4096,
          blocks: 1e6,
          bfree: 5e5,
          bavail: 5e5,
          files: FS.nextInode,
          ffree: FS.nextInode - 1,
          fsid: 42,
          flags: 2,
          namelen: 255,
        };
  
        if (node.node_ops.statfs) {
          Object.assign(rtn, node.node_ops.statfs(node.mount.opts.root));
        }
        return rtn;
      },
  create(path, mode = 0o666) {
        mode &= 4095;
        mode |= 32768;
        return FS.mknod(path, mode, 0);
      },
  mkdir(path, mode = 0o777) {
        mode &= 511 | 512;
        mode |= 16384;
        return FS.mknod(path, mode, 0);
      },
  mkdirTree(path, mode) {
        var dirs = path.split('/');
        var d = '';
        for (var dir of dirs) {
          if (!dir) continue;
          if (d || PATH.isAbs(path)) d += '/';
          d += dir;
          try {
            FS.mkdir(d, mode);
          } catch(e) {
            if (e.errno != 20) throw e;
          }
        }
      },
  mkdev(path, mode, dev) {
        if (typeof dev == 'undefined') {
          dev = mode;
          mode = 0o666;
        }
        mode |= 8192;
        return FS.mknod(path, mode, dev);
      },
  symlink(oldpath, newpath) {
        if (!PATH_FS.resolve(oldpath)) {
          throw new FS.ErrnoError(44);
        }
        var lookup = FS.lookupPath(newpath, { parent: true });
        var parent = lookup.node;
        if (!parent) {
          throw new FS.ErrnoError(44);
        }
        var newname = PATH.basename(newpath);
        var errCode = FS.mayCreate(parent, newname);
        if (errCode) {
          throw new FS.ErrnoError(errCode);
        }
        if (!parent.node_ops.symlink) {
          throw new FS.ErrnoError(63);
        }
        return parent.node_ops.symlink(parent, newname, oldpath);
      },
  link(oldpath, newpath, flags) {
        var lookup = FS.lookupPath(newpath, { parent: true });
        var parent = lookup.node;
        if (!parent) {
          throw new FS.ErrnoError(44);
        }
        var newname = PATH.basename(newpath);
        var errCode = FS.mayCreate(parent, newname);
        if (errCode) {
          throw new FS.ErrnoError(errCode);
        }
        // Hardlinks are only supported by filesystem backends that provide a
        // `link` node op (e.g. NODERAWFS backed by the host). NODEFS omits it:
        // a host hardlink cannot be confined to the mount root.
        if (!parent.node_ops.link) {
          throw new FS.ErrnoError(34);
        }
        return parent.node_ops.link(parent, newname, oldpath, flags);
      },
  rename(old_path, new_path) {
        var old_dirname = PATH.dirname(old_path);
        var new_dirname = PATH.dirname(new_path);
        var old_name = PATH.basename(old_path);
        var new_name = PATH.basename(new_path);
        // parents must exist
        var lookup, old_dir, new_dir;
  
        // let the errors from non existent directories percolate up
        lookup = FS.lookupPath(old_path, { parent: true });
        old_dir = lookup.node;
        lookup = FS.lookupPath(new_path, { parent: true });
        new_dir = lookup.node;
  
        if (!old_dir || !new_dir) throw new FS.ErrnoError(44);
        // need to be part of the same mount
        if (old_dir.mount !== new_dir.mount) {
          throw new FS.ErrnoError(75);
        }
        // source must exist
        var old_node = FS.lookupNode(old_dir, old_name);
        // old path should not be an ancestor of the new path
        var relative = PATH_FS.relative(old_path, new_dirname);
        if (relative.charAt(0) !== '.') {
          throw new FS.ErrnoError(28);
        }
        // new path should not be an ancestor of the old path
        relative = PATH_FS.relative(new_path, old_dirname);
        if (relative.charAt(0) !== '.') {
          throw new FS.ErrnoError(55);
        }
        // see if the new path already exists
        var new_node;
        try {
          new_node = FS.lookupNode(new_dir, new_name);
        } catch (e) {
          // not fatal
        }
        // early out if nothing needs to change
        if (old_node === new_node) {
          return;
        }
        // we'll need to delete the old entry
        var isdir = FS.isDir(old_node.mode);
        var errCode = FS.mayDelete(old_dir, old_name, isdir);
        if (errCode) {
          throw new FS.ErrnoError(errCode);
        }
        // need delete permissions if we'll be overwriting.
        // need create permissions if new doesn't already exist.
        errCode = new_node ?
          FS.mayDelete(new_dir, new_name, isdir) :
          FS.mayCreate(new_dir, new_name);
        if (errCode) {
          throw new FS.ErrnoError(errCode);
        }
        if (!old_dir.node_ops.rename) {
          throw new FS.ErrnoError(63);
        }
        if (FS.isMountpoint(old_node) || (new_node && FS.isMountpoint(new_node))) {
          throw new FS.ErrnoError(10);
        }
        // if we are going to change the parent, check write permissions
        if (new_dir !== old_dir) {
          errCode = FS.nodePermissions(old_dir, 'w');
          if (errCode) {
            throw new FS.ErrnoError(errCode);
          }
        }
        // remove the node from the lookup hash
        FS.hashRemoveNode(old_node);
        // do the underlying fs rename
        try {
          old_dir.node_ops.rename(old_node, new_dir, new_name);
          // update old node (we do this here to avoid each backend
          // needing to)
          old_node.parent = new_dir;
        } catch (e) {
          throw e;
        } finally {
          // add the node back to the hash (in case node_ops.rename
          // changed its name)
          FS.hashAddNode(old_node);
        }
      },
  rmdir(path) {
        var lookup = FS.lookupPath(path, { parent: true });
        var parent = lookup.node;
        var name = PATH.basename(path);
        var node = FS.lookupNode(parent, name);
        var errCode = FS.mayDelete(parent, name, true);
        if (errCode) {
          throw new FS.ErrnoError(errCode);
        }
        if (!parent.node_ops.rmdir) {
          throw new FS.ErrnoError(63);
        }
        if (FS.isMountpoint(node)) {
          throw new FS.ErrnoError(10);
        }
        parent.node_ops.rmdir(parent, name);
        FS.destroyNode(node);
      },
  readdir(path) {
        var lookup = FS.lookupPath(path, { follow: true });
        var node = lookup.node;
        var readdir = FS.checkOpExists(node.node_ops.readdir, 54);
        return readdir(node);
      },
  unlink(path) {
        var lookup = FS.lookupPath(path, { parent: true });
        var parent = lookup.node;
        if (!parent) {
          throw new FS.ErrnoError(44);
        }
        var name = PATH.basename(path);
        var node = FS.lookupNode(parent, name);
        var errCode = FS.mayDelete(parent, name, false);
        if (errCode) {
          // According to POSIX, we should map EISDIR to EPERM, but
          // we instead do what Linux does (and we must, as we use
          // the musl linux libc).
          throw new FS.ErrnoError(errCode);
        }
        if (!parent.node_ops.unlink) {
          throw new FS.ErrnoError(63);
        }
        if (FS.isMountpoint(node)) {
          throw new FS.ErrnoError(10);
        }
        parent.node_ops.unlink(parent, name);
        FS.destroyNode(node);
      },
  readlink(path) {
        var lookup = FS.lookupPath(path);
        var link = lookup.node;
        if (!link) {
          throw new FS.ErrnoError(44);
        }
        if (!link.node_ops.readlink) {
          throw new FS.ErrnoError(28);
        }
        return link.node_ops.readlink(link);
      },
  stat(path, dontFollow) {
        var lookup = FS.lookupPath(path, { follow: !dontFollow });
        var node = lookup.node;
        var getattr = FS.checkOpExists(node.node_ops.getattr, 63);
        return getattr(node);
      },
  fstat(fd) {
        var stream = FS.getStreamChecked(fd);
        var node = stream.node;
        var getattr = stream.stream_ops.getattr;
        var arg = getattr ? stream : node;
        getattr ??= node.node_ops.getattr;
        FS.checkOpExists(getattr, 63)
        return getattr(arg);
      },
  lstat(path) {
        return FS.stat(path, true);
      },
  doChmod(stream, node, mode, dontFollow) {
        FS.doSetAttr(stream, node, {
          mode: (mode & 4095) | (node.mode & ~4095),
          ctime: Date.now(),
          dontFollow
        });
      },
  chmod(path, mode, dontFollow) {
        var node;
        if (typeof path == 'string') {
          var lookup = FS.lookupPath(path, { follow: !dontFollow });
          node = lookup.node;
        } else {
          node = path;
        }
        FS.doChmod(null, node, mode, dontFollow);
      },
  lchmod(path, mode) {
        FS.chmod(path, mode, true);
      },
  fchmod(fd, mode) {
        var stream = FS.getStreamChecked(fd);
        FS.doChmod(stream, stream.node, mode, false);
      },
  doChown(stream, node, dontFollow) {
        FS.doSetAttr(stream, node, {
          timestamp: Date.now(),
          dontFollow
          // we ignore the uid / gid for now
        });
      },
  chown(path, uid, gid, dontFollow) {
        var node;
        if (typeof path == 'string') {
          var lookup = FS.lookupPath(path, { follow: !dontFollow });
          node = lookup.node;
        } else {
          node = path;
        }
        FS.doChown(null, node, dontFollow);
      },
  lchown(path, uid, gid) {
        FS.chown(path, uid, gid, true);
      },
  fchown(fd, uid, gid) {
        var stream = FS.getStreamChecked(fd);
        FS.doChown(stream, stream.node, false);
      },
  doTruncate(stream, node, len) {
        if (FS.isDir(node.mode)) {
          throw new FS.ErrnoError(31);
        }
        if (!FS.isFile(node.mode)) {
          throw new FS.ErrnoError(28);
        }
        var errCode = FS.nodePermissions(node, 'w');
        if (errCode) {
          throw new FS.ErrnoError(errCode);
        }
        FS.doSetAttr(stream, node, {
          size: len,
          timestamp: Date.now()
        });
      },
  truncate(path, len) {
        if (len < 0) {
          throw new FS.ErrnoError(28);
        }
        var node;
        if (typeof path == 'string') {
          var lookup = FS.lookupPath(path, { follow: true });
          node = lookup.node;
        } else {
          node = path;
        }
        FS.doTruncate(null, node, len);
      },
  ftruncate(fd, len) {
        var stream = FS.getStreamChecked(fd);
        if (len < 0 || (stream.flags & 2097155) === 0) {
          throw new FS.ErrnoError(28);
        }
        FS.doTruncate(stream, stream.node, len);
      },
  utime(path, atime, mtime, dontFollow) {
        var lookup = FS.lookupPath(path, { follow: !dontFollow });
        FS.doSetAttr(null, lookup.node, {
          atime: atime,
          mtime: mtime,
          dontFollow
        });
      },
  open(path, flags, mode = 0o666) {
        if (path === '') {
          throw new FS.ErrnoError(44);
        }
        flags = FS_modeStringToFlags(flags);
        if ((flags & 64)) {
          mode = (mode & 4095) | 32768;
        } else {
          mode = 0;
        }
        var node;
        var isDirPath;
        if (typeof path == 'object') {
          node = path;
        } else {
          isDirPath = path.endsWith('/');
          // noent_okay makes it so that if the final component of the path
          // doesn't exist, lookupPath returns `node: undefined`. `path` will be
          // updated to point to the target of all symlinks.
          var lookup = FS.lookupPath(path, {
            follow: !(flags & 131072),
            noent_okay: true
          });
          node = lookup.node;
          path = lookup.path;
        }
        // perhaps we need to create the node
        var created = false;
        if ((flags & 64)) {
          if (node) {
            // if O_CREAT and O_EXCL are set, error out if the node already exists
            if ((flags & 128)) {
              throw new FS.ErrnoError(20);
            }
          } else if (isDirPath) {
            throw new FS.ErrnoError(31);
          } else {
            // node doesn't exist, try to create it
            // Ignore the permission bits here to ensure we can `open` this new
            // file below. We use chmod below to apply the permissions once the
            // file is open.
            node = FS.mknod(path, mode | 0o777, 0);
            created = true;
          }
        }
        if (!node) {
          throw new FS.ErrnoError(44);
        }
        // can't truncate a device
        if (FS.isChrdev(node.mode)) {
          flags &= ~512;
        }
        // if asked only for a directory, then this must be one
        if ((flags & 65536) && !FS.isDir(node.mode)) {
          throw new FS.ErrnoError(54);
        }
        // check permissions, if this is not a file we just created now (it is ok to
        // create and write to a file with read-only permissions; it is read-only
        // for later use)
        if (!created) {
          var errCode = FS.mayOpen(node, flags);
          if (errCode) {
            throw new FS.ErrnoError(errCode);
          }
        }
        // do truncation if necessary
        if ((flags & 512) && !created) {
          FS.truncate(node, 0);
        }
        // we've already handled these, don't pass down to the underlying vfs
        flags &= ~(128 | 512 | 131072);
  
        // register the stream with the filesystem
        var stream = FS.createStream({
          node,
          path: FS.getPath(node),  // we want the absolute path to the node
          flags,
          seekable: true,
          position: 0,
          stream_ops: node.stream_ops,
          // used by the file family libc calls (fopen, fwrite, ferror, etc.)
          ungotten: [],
          error: false
        });
        // call the new stream's open function
        if (stream.stream_ops.open) {
          stream.stream_ops.open(stream);
        }
        if (created) {
          FS.chmod(node, mode & 0o777);
        }
        return stream;
      },
  close(stream) {
        if (FS.isClosed(stream)) {
          throw new FS.ErrnoError(8);
        }
        if (stream.getdents) stream.getdents = null; // free readdir state
        // The fd is going away: wake anything waiting on it (poll/epoll) with
        // POLLNVAL so a blocking wait unblocks and an epoll registration is evicted
        // on its next derive. Only sockets/pipes/epoll ever carry a wait-queue, so
        // for every other stream (incl. nodeless noderawfs stdio) this is a no-op.
        stream.node?.notifyListeners(32);
        try {
          if (stream.stream_ops.close) {
            stream.stream_ops.close(stream);
          }
        } catch (e) {
          throw e;
        } finally {
          FS.closeStream(stream.fd);
        }
        stream.fd = null;
      },
  isClosed(stream) {
        return stream.fd === null;
      },
  llseek(stream, offset, whence) {
        if (FS.isClosed(stream)) {
          throw new FS.ErrnoError(8);
        }
        if (!stream.seekable || !stream.stream_ops.llseek) {
          throw new FS.ErrnoError(70);
        }
        if (whence != 0 && whence != 1 && whence != 2) {
          throw new FS.ErrnoError(28);
        }
        stream.position = stream.stream_ops.llseek(stream, offset, whence);
        stream.ungotten = [];
        return stream.position;
      },
  read(stream, buffer, offset, length, position) {
        assert(offset >= 0);
        if (length < 0 || position < 0) {
          throw new FS.ErrnoError(28);
        }
        if (FS.isClosed(stream)) {
          throw new FS.ErrnoError(8);
        }
        if ((stream.flags & 2097155) === 1) {
          throw new FS.ErrnoError(8);
        }
        if (FS.isDir(stream.node.mode)) {
          throw new FS.ErrnoError(31);
        }
        if (!stream.stream_ops.read) {
          throw new FS.ErrnoError(28);
        }
        var seeking = typeof position != 'undefined';
        if (!seeking) {
          position = stream.position;
        } else if (!stream.seekable) {
          throw new FS.ErrnoError(70);
        }
        var bytesRead = stream.stream_ops.read(stream, buffer, offset, length, position);
        if (!seeking) stream.position += bytesRead;
        return bytesRead;
      },
  write(stream, buffer, offset, length, position, canOwn) {
        assert(offset >= 0);
        assert(buffer.subarray, 'FS.write expects a TypedArray');
        if (length < 0 || position < 0) {
          throw new FS.ErrnoError(28);
        }
        if (FS.isClosed(stream)) {
          throw new FS.ErrnoError(8);
        }
        if ((stream.flags & 2097155) === 0) {
          throw new FS.ErrnoError(8);
        }
        if (FS.isDir(stream.node.mode)) {
          throw new FS.ErrnoError(31);
        }
        if (!stream.stream_ops.write) {
          throw new FS.ErrnoError(28);
        }
        if (stream.seekable && stream.flags & 1024) {
          // seek to the end before writing in append mode
          FS.llseek(stream, 0, 2);
        }
        var seeking = typeof position != 'undefined';
        if (!seeking) {
          position = stream.position;
        } else if (!stream.seekable) {
          throw new FS.ErrnoError(70);
        }
        var bytesWritten = stream.stream_ops.write(stream, buffer, offset, length, position, canOwn);
        if (!seeking) stream.position += bytesWritten;
        return bytesWritten;
      },
  mmap(stream, length, position, prot, flags) {
        // User requests writing to file (prot & PROT_WRITE != 0).
        // Checking if we have permissions to write to the file unless
        // MAP_PRIVATE flag is set. According to POSIX spec it is possible
        // to write to file opened in read-only mode with MAP_PRIVATE flag,
        // as all modifications will be visible only in the memory of
        // the current process.
        if ((prot & 2)
            && !(flags & 2)
            && (stream.flags & 2097155) !== 2) {
          throw new FS.ErrnoError(2);
        }
        if ((stream.flags & 2097155) === 1) {
          throw new FS.ErrnoError(2);
        }
        if (!stream.stream_ops.mmap) {
          throw new FS.ErrnoError(43);
        }
        if (!length) {
          throw new FS.ErrnoError(28);
        }
        return stream.stream_ops.mmap(stream, length, position, prot, flags);
      },
  msync(stream, buffer, offset, length, mmapFlags) {
        assert(offset >= 0);
        if (!stream.stream_ops.msync) {
          return 0;
        }
        return stream.stream_ops.msync(stream, buffer, offset, length, mmapFlags);
      },
  ioctl(stream, cmd, arg) {
        if (!stream.stream_ops.ioctl) {
          throw new FS.ErrnoError(59);
        }
        return stream.stream_ops.ioctl(stream, cmd, arg);
      },
  readFile(path, opts = {}) {
        opts.flags = opts.flags ?? 0;
        opts.encoding = opts.encoding ?? 'binary';
        if (opts.encoding !== 'utf8' && opts.encoding !== 'binary') {
          abort(`Invalid encoding type "${opts.encoding}"`);
        }
        var stream = FS.open(path, opts.flags);
        var stat = FS.stat(path);
        var length = stat.size;
        var buf = new Uint8Array(length);
        FS.read(stream, buf, 0, length, 0);
        if (opts.encoding === 'utf8') {
          buf = UTF8ArrayToString(buf);
        }
        FS.close(stream);
        return buf;
      },
  writeFile(path, data, opts = {}) {
        opts.flags = opts.flags ?? 577;
        var stream = FS.open(path, opts.flags, opts.mode);
        data = FS_fileDataToTypedArray(data);
        FS.write(stream, data, 0, data.byteLength, undefined, opts.canOwn);
        FS.close(stream);
      },
  cwd:() => FS.currentPath,
  chdir(path) {
        var lookup = FS.lookupPath(path, { follow: true });
        if (lookup.node === null) {
          throw new FS.ErrnoError(44);
        }
        if (!FS.isDir(lookup.node.mode)) {
          throw new FS.ErrnoError(54);
        }
        var errCode = FS.nodePermissions(lookup.node, 'x');
        if (errCode) {
          throw new FS.ErrnoError(errCode);
        }
        FS.currentPath = lookup.path;
      },
  createDefaultDirectories() {
        FS.mkdir('/tmp');
        FS.mkdir('/home');
        FS.mkdir('/home/web_user');
      },
  createDefaultDevices() {
        // create /dev
        FS.mkdir('/dev');
        // setup /dev/null
        FS.registerDevice(FS.makedev(1, 3), {
          read: () => 0,
          write: (stream, buffer, offset, length, pos) => length,
          llseek: () => 0,
        });
        FS.mkdev('/dev/null', FS.makedev(1, 3));
        // setup /dev/tty and /dev/tty1
        // stderr needs to print output using err() rather than out()
        // so we register a second tty just for it.
        TTY.register(FS.makedev(5, 0), TTY.default_tty_ops);
        TTY.register(FS.makedev(6, 0), TTY.default_tty1_ops);
        FS.mkdev('/dev/tty', FS.makedev(5, 0));
        FS.mkdev('/dev/tty1', FS.makedev(6, 0));
        // setup /dev/[u]random
        // use a buffer to avoid overhead of individual crypto calls per byte
        var randomBuffer = new Uint8Array(1024), randomLeft = 0;
        var randomByte = () => {
          if (!randomLeft) {
            randomFill(randomBuffer);
            randomLeft = randomBuffer.byteLength;
          }
          return randomBuffer[--randomLeft];
        };
        FS.createDevice('/dev', 'random', randomByte);
        FS.createDevice('/dev', 'urandom', randomByte);
        // we're not going to emulate the actual shm device,
        // just create the tmp dirs that reside in it commonly
        FS.mkdir('/dev/shm');
        FS.mkdir('/dev/shm/tmp');
      },
  createSpecialDirectories() {
        // create /proc/self/fd which allows /proc/self/fd/6 => readlink gives the
        // name of the stream for fd 6 (see test_unistd_ttyname)
        FS.mkdir('/proc');
        var proc_self = FS.mkdir('/proc/self');
        FS.mkdir('/proc/self/fd');
        FS.mount({
          mount() {
            var node = FS.createNode(proc_self, 'fd', 16895, 73);
            node.stream_ops = {
              llseek: MEMFS.stream_ops.llseek,
            };
            node.node_ops = {
              lookup(parent, name) {
                var fd = +name;
                var stream = FS.getStreamChecked(fd);
                var ret = {
                  parent: null,
                  mount: { mountpoint: 'fake' },
                  node_ops: { readlink: () => stream.path },
                  id: fd + 1,
                };
                ret.parent = ret; // make it look like a simple root node
                return ret;
              },
              readdir() {
                return Array.from(FS.streams.entries())
                  .filter(([k, v]) => v)
                  .map(([k, v]) => k.toString());
              }
            };
            return node;
          }
        }, {}, '/proc/self/fd');
      },
  createStandardStreams(input, output, error) {
        // TODO deprecate the old functionality of a single
        // input / output callback and that utilizes FS.createDevice
        // and instead require a unique set of stream ops
  
        // by default, we symlink the standard streams to the
        // default tty devices. however, if the standard streams
        // have been overwritten we create a unique device for
        // them instead.
        if (input) {
          FS.createDevice('/dev', 'stdin', input);
        } else {
          FS.symlink('/dev/tty', '/dev/stdin');
        }
        if (output) {
          FS.createDevice('/dev', 'stdout', null, output);
        } else {
          FS.symlink('/dev/tty', '/dev/stdout');
        }
        if (error) {
          FS.createDevice('/dev', 'stderr', null, error);
        } else {
          FS.symlink('/dev/tty1', '/dev/stderr');
        }
  
        // open default streams for the stdin, stdout and stderr devices
        var stdin = FS.open('/dev/stdin', 0);
        var stdout = FS.open('/dev/stdout', 1);
        var stderr = FS.open('/dev/stderr', 1);
        assert(stdin.fd === 0, `invalid handle for stdin (${stdin.fd})`);
        assert(stdout.fd === 1, `invalid handle for stdout (${stdout.fd})`);
        assert(stderr.fd === 2, `invalid handle for stderr (${stderr.fd})`);
      },
  staticInit() {
        FS.nameTable = new Array(4096);
  
        FS.mount(MEMFS, {}, '/');
  
        FS.createDefaultDirectories();
        FS.createDefaultDevices();
        FS.createSpecialDirectories();
  
        FS.filesystems = {
          'MEMFS': MEMFS,
        };
      },
  init(input, output, error) {
        assert(!FS.initialized, 'FS.init was previously called. If you want to initialize later with custom parameters, remove any earlier calls (note that one is automatically added to the generated code)');
        FS.initialized = true;
  
        // Allow Module.stdin etc. to provide defaults, if none explicitly passed to us here
  
        FS.createStandardStreams(input, output, error);
      },
  quit() {
        FS.initialized = false;
        // force-flush all streams, so we get musl std streams printed out
        _fflush(0);
        // close all of our streams
        for (var stream of FS.streams) {
          if (stream) {
            FS.close(stream);
          }
        }
      },
  findObject(path, dontResolveLastLink) {
        var ret = FS.analyzePath(path, dontResolveLastLink);
        if (!ret.exists) {
          return null;
        }
        return ret.object;
      },
  analyzePath(path, dontResolveLastLink) {
        // operate from within the context of the symlink's target
        try {
          var lookup = FS.lookupPath(path, { follow: !dontResolveLastLink });
          path = lookup.path;
        } catch (e) {
        }
        var ret = {
          isRoot: false, exists: false, error: 0, name: null, path: null, object: null,
          parentExists: false, parentPath: null, parentObject: null
        };
        try {
          var lookup = FS.lookupPath(path, { parent: true });
          ret.parentExists = true;
          ret.parentPath = lookup.path;
          ret.parentObject = lookup.node;
          ret.name = PATH.basename(path);
          lookup = FS.lookupPath(path, { follow: !dontResolveLastLink });
          ret.exists = true;
          ret.path = lookup.path;
          ret.object = lookup.node;
          ret.name = lookup.node.name;
          ret.isRoot = lookup.path === '/';
        } catch (e) {
          ret.error = e.errno;
        };
        return ret;
      },
  createPath(parent, path, canRead, canWrite) {
        parent = typeof parent == 'string' ? parent : FS.getPath(parent);
        var parts = path.split('/').reverse();
        while (parts.length) {
          var part = parts.pop();
          if (!part) continue;
          var current = PATH.join2(parent, part);
          try {
            FS.mkdir(current);
          } catch (e) {
            if (e.errno != 20) throw e;
          }
          parent = current;
        }
        return current;
      },
  createFile(parent, name, properties, canRead, canWrite) {
        var path = PATH.join2(typeof parent == 'string' ? parent : FS.getPath(parent), name);
        var mode = FS_getMode(canRead, canWrite);
        return FS.create(path, mode);
      },
  createDataFile(parent, name, data, canRead, canWrite, canOwn) {
        var path = name;
        if (parent) {
          parent = typeof parent == 'string' ? parent : FS.getPath(parent);
          path = name ? PATH.join2(parent, name) : parent;
        }
        var mode = FS_getMode(canRead, canWrite);
        var node = FS.create(path, mode);
        if (data) {
          data = FS_fileDataToTypedArray(data);
          // make sure we can write to the file
          FS.chmod(node, mode | 146);
          var stream = FS.open(node, 577);
          FS.write(stream, data, 0, data.length, 0, canOwn);
          FS.close(stream);
          FS.chmod(node, mode);
        }
      },
  createDevice(parent, name, input, output) {
        var path = PATH.join2(typeof parent == 'string' ? parent : FS.getPath(parent), name);
        var mode = FS_getMode(!!input, !!output);
        FS.createDevice.major ??= 64;
        var dev = FS.makedev(FS.createDevice.major++, 0);
        // Create a fake device that a set of stream ops to emulate
        // the old behavior.
        FS.registerDevice(dev, {
          open(stream) {
            stream.seekable = false;
          },
          close(stream) {
            // flush any pending line data
            if (output?.buffer?.length) {
              output(10);
            }
          },
          read(stream, buffer, offset, length, pos /* ignored */) {
            var bytesRead = 0;
            for (var i = 0; i < length; i++) {
              var result;
              try {
                result = input();
              } catch (e) {
                throw new FS.ErrnoError(29);
              }
              if (result === undefined && !bytesRead) {
                throw new FS.ErrnoError(6);
              }
              if (result === null || result === undefined) break;
              bytesRead++;
              buffer[offset+i] = result;
            }
            if (bytesRead) {
              stream.node.atime = Date.now();
            }
            return bytesRead;
          },
          write(stream, buffer, offset, length, pos) {
            for (var i = 0; i < length; i++) {
              try {
                output(buffer[offset+i]);
              } catch (e) {
                throw new FS.ErrnoError(29);
              }
            }
            if (length) {
              stream.node.mtime = stream.node.ctime = Date.now();
            }
            return i;
          }
        });
        return FS.mkdev(path, mode, dev);
      },
  forceLoadFile(obj) {
        if (obj.isDevice || obj.isFolder || obj.link || obj.contents) return true;
        if (globalThis.XMLHttpRequest) {
          abort('Lazy loading should have been performed (contents set) in createLazyFile, but it was not. Lazy loading only works in web workers. Use --embed-file or --preload-file in emcc on the main thread.');
        } else { // Command-line.
          try {
            obj.contents = readBinary(obj.url);
          } catch (e) {
            throw new FS.ErrnoError(29);
          }
        }
      },
  createLazyFile(parent, name, url, canRead, canWrite) {
        // Lazy chunked Uint8Array (implements get and length from Uint8Array).
        // Actual getting is abstracted away for eventual reuse.
        class LazyUint8Array {
          lengthKnown = false;
          chunks = []; // Loaded chunks. Index is the chunk number
          get(idx) {
            if (idx > this.length-1 || idx < 0) {
              return undefined;
            }
            var chunkOffset = idx % this.chunkSize;
            var chunkNum = (idx / this.chunkSize)|0;
            return this.getter(chunkNum)[chunkOffset];
          }
          setDataGetter(getter) {
            this.getter = getter;
          }
          cacheLength() {
            // Find length
            var xhr = new XMLHttpRequest();
            xhr.open('HEAD', url, false);
            xhr.send(null);
            if (!(xhr.status >= 200 && xhr.status < 300 || xhr.status === 304)) abort(`Couldn't load ${url}. Status: ${xhr.status}`);
            var datalength = Number(xhr.getResponseHeader('Content-length'));
            var header;
            var hasByteServing = (header = xhr.getResponseHeader('Accept-Ranges')) && header === 'bytes';
            var usesGzip = (header = xhr.getResponseHeader('Content-Encoding')) && header === 'gzip';
  
            var chunkSize = 1024*1024; // Chunk size in bytes
  
            if (!hasByteServing) chunkSize = datalength;
  
            // Function to get a range from the remote URL.
            var doXHR = (from, to) => {
              if (from > to) abort(`invalid range (${from}, ${to}) or no bytes requested!`);
              if (to > datalength-1) abort(`only ${datalength} bytes available! programmer error!`);
  
              // TODO: Use mozResponseArrayBuffer, responseStream, etc. if available.
              var xhr = new XMLHttpRequest();
              xhr.open('GET', url, false);
              if (datalength !== chunkSize) xhr.setRequestHeader('Range', `bytes=${from}-${to}`);
  
              // Some hints to the browser that we want binary data.
              xhr.responseType = 'arraybuffer';
              if (xhr.overrideMimeType) {
                xhr.overrideMimeType('text/plain; charset=x-user-defined');
              }
  
              xhr.send(null);
              if (!(xhr.status >= 200 && xhr.status < 300 || xhr.status === 304)) abort(`Couldn't load ${url}. Status: ${xhr.status}`);
              if (xhr.response !== undefined) {
                return new Uint8Array(/** @type{Array<number>} */(xhr.response || []));
              }
              return intArrayFromString(xhr.responseText ?? '', true);
            };
            var lazyArray = this;
            lazyArray.setDataGetter((chunkNum) => {
              var start = chunkNum * chunkSize;
              var end = (chunkNum+1) * chunkSize - 1; // including this byte
              end = Math.min(end, datalength-1); // if datalength-1 is selected, this is the last block
              if (typeof lazyArray.chunks[chunkNum] == 'undefined') {
                lazyArray.chunks[chunkNum] = doXHR(start, end);
              }
              if (typeof lazyArray.chunks[chunkNum] == 'undefined') abort('doXHR failed!');
              return lazyArray.chunks[chunkNum];
            });
  
            if (usesGzip || !datalength) {
              // if the server uses gzip or doesn't supply the length, we have to download the whole file to get the (uncompressed) length
              chunkSize = datalength = 1; // this will force getter(0)/doXHR do download the whole file
              datalength = this.getter(0).length;
              chunkSize = datalength;
              out('LazyFiles on gzip forces download of the whole file when length is accessed');
            }
  
            this._length = datalength;
            this._chunkSize = chunkSize;
            this.lengthKnown = true;
          }
          get length() {
            if (!this.lengthKnown) {
              this.cacheLength();
            }
            return this._length;
          }
          get chunkSize() {
            if (!this.lengthKnown) {
              this.cacheLength();
            }
            return this._chunkSize;
          }
        }
  
        if (globalThis.XMLHttpRequest) {
          if (!ENVIRONMENT_IS_WORKER) abort('Cannot do synchronous binary XHRs outside webworkers in modern browsers. Use --embed-file or --preload-file in emcc');
          var lazyArray = new LazyUint8Array();
          var properties = { isDevice: false, contents: lazyArray };
        } else {
          var properties = { isDevice: false, url: url };
        }
  
        var node = FS.createFile(parent, name, properties, canRead, canWrite);
        // This is a total hack, but I want to get this lazy file code out of the
        // core of MEMFS. If we want to keep this lazy file concept I feel it should
        // be its own thin LAZYFS proxying calls to MEMFS.
        if (properties.contents) {
          node.contents = properties.contents;
        } else if (properties.url) {
          node.contents = null;
          node.url = properties.url;
        }
        // Add a function that defers querying the file size until it is asked the first time.
        Object.defineProperties(node, {
          usedBytes: {
            get: function() { return this.contents.length; }
          }
        });
        // override each stream op with one that tries to force load the lazy file first
        var stream_ops = {};
        for (const [key, fn] of Object.entries(node.stream_ops)) {
          stream_ops[key] = (...args) => {
            FS.forceLoadFile(node);
            return fn(...args);
          };
        }
        function writeChunks(stream, buffer, offset, length, position) {
          var contents = stream.node.contents;
          if (position >= contents.length)
            return 0;
          var size = Math.min(contents.length - position, length);
          assert(size >= 0);
          if (contents.slice) { // normal array
            for (var i = 0; i < size; i++) {
              buffer[offset + i] = contents[position + i];
            }
          } else {
            for (var i = 0; i < size; i++) { // LazyUint8Array from sync binary XHR
              buffer[offset + i] = contents.get(position + i);
            }
          }
          return size;
        }
        // use a custom read function
        stream_ops.read = (stream, buffer, offset, length, position) => {
          FS.forceLoadFile(node);
          return writeChunks(stream, buffer, offset, length, position)
        };
        // use a custom mmap function
        stream_ops.mmap = (stream, length, position, prot, flags) => {
          FS.forceLoadFile(node);
          var ptr = mmapAlloc(length);
          if (!ptr) {
            throw new FS.ErrnoError(48);
          }
          writeChunks(stream, HEAP8, ptr, length, position);
          return { ptr, allocated: true };
        };
        node.stream_ops = stream_ops;
        return node;
      },
  };
  
  
  
  
  
  /** not-@type {!BigInt64Array} */
  var HEAP64;
  
  var SYSCALLS = {
  currentUmask:18,
  calculateAt(dirfd, path, allowEmpty) {
        if (PATH.isAbs(path)) {
          return path;
        }
        // relative path
        var dir;
        if (dirfd === -100) {
          dir = FS.cwd();
        } else {
          var dirstream = SYSCALLS.getStreamFromFD(dirfd);
          dir = dirstream.path;
        }
        if (path.length == 0) {
          if (!allowEmpty) {
            throw new FS.ErrnoError(44);;
          }
          return dir;
        }
        return dir + '/' + path;
      },
  writeStat(buf, stat) {
        HEAPU32[((buf)/4)] = stat.dev;
        HEAPU32[(((buf)+(4))/4)] = stat.mode;
        HEAPU64[(((buf)+(8))/8)] = BigInt(stat.nlink);
        HEAPU32[(((buf)+(16))/4)] = stat.uid;
        HEAPU32[(((buf)+(20))/4)] = stat.gid;
        HEAPU32[(((buf)+(24))/4)] = stat.rdev;
        HEAP64[(((buf)+(32))/8)] = BigInt(stat.size);
        HEAP32[(((buf)+(40))/4)] = 4096;
        HEAP32[(((buf)+(44))/4)] = stat.blocks;
        var atime = stat.atime.getTime();
        var mtime = stat.mtime.getTime();
        var ctime = stat.ctime.getTime();
        HEAP64[(((buf)+(48))/8)] = BigInt(Math.floor(atime / 1000));
        HEAPU64[(((buf)+(56))/8)] = BigInt((atime % 1000) * 1000 * 1000);
        HEAP64[(((buf)+(64))/8)] = BigInt(Math.floor(mtime / 1000));
        HEAPU64[(((buf)+(72))/8)] = BigInt((mtime % 1000) * 1000 * 1000);
        HEAP64[(((buf)+(80))/8)] = BigInt(Math.floor(ctime / 1000));
        HEAPU64[(((buf)+(88))/8)] = BigInt((ctime % 1000) * 1000 * 1000);
        HEAP64[(((buf)+(96))/8)] = BigInt(stat.ino);
        return 0;
      },
  writeStatFs(buf, stats) {
        HEAPU32[(((buf)+(8))/4)] = stats.bsize;
        HEAPU32[(((buf)+(72))/4)] = stats.bsize;
        HEAP64[(((buf)+(16))/8)] = BigInt(stats.blocks);
        HEAP64[(((buf)+(24))/8)] = BigInt(stats.bfree);
        HEAP64[(((buf)+(32))/8)] = BigInt(stats.bavail);
        HEAP64[(((buf)+(40))/8)] = BigInt(stats.files);
        HEAP64[(((buf)+(48))/8)] = BigInt(stats.ffree);
        HEAPU32[(((buf)+(56))/4)] = stats.fsid;
        HEAPU32[(((buf)+(80))/4)] = stats.flags;  // ST_NOSUID
        HEAPU32[(((buf)+(64))/4)] = stats.namelen;
      },
  doMsync(addr, stream, len, flags, offset) {
        if (!FS.isFile(stream.node.mode)) {
          throw new FS.ErrnoError(43);
        }
        if (flags & 2) {
          // MAP_PRIVATE calls need not to be synced back to underlying fs
          return 0;
        }
        var buffer = HEAPU8.subarray(addr, addr + len);
        FS.msync(stream, buffer, offset, len, flags);
      },
  getStreamFromFD(fd) {
        var stream = FS.getStreamChecked(fd);
        return stream;
      },
  varargs:undefined,
  getStr(ptr) {
        var ret = UTF8ToString(ptr);
        return ret;
      },
  };
  
  
  /** @type {!Int16Array} */
  var HEAP16;
  function ___syscall_fcntl64(fd, cmd, varargs) {
    varargs = bigintToI53Checked(varargs);
  
  
  SYSCALLS.varargs = varargs;
  try {
  
      var stream = SYSCALLS.getStreamFromFD(fd);
      switch (cmd) {
        case 0: {
          var arg = syscallGetVarargI();
          if (arg < 0) {
            return -28;
          }
          while (FS.streams[arg]) {
            arg++;
          }
          var newStream;
          newStream = FS.dupStream(stream, arg);
          return newStream.fd;
        }
        case 1:
        case 2:
          return 0;  // FD_CLOEXEC makes no sense for a single process.
        case 3:
          return stream.flags;
        case 4: {
          var arg = syscallGetVarargI();
          var mask = 289792;
          stream.flags = (stream.flags & ~mask) | (arg & mask);
          return 0;
        }
        case 5: {
          var arg = syscallGetVarargP();
          var offset = 0;
          // We're always unlocked.
          HEAP16[(((arg)+(offset))/2)] = 2;
          return 0;
        }
        case 6:
        case 7:
          // Pretend that the locking is successful. These are process-level locks,
          // and Emscripten programs are a single process. If we supported linking a
          // filesystem between programs, we'd need to do more here.
          // See https://github.com/emscripten-core/emscripten/issues/23697
          return 0;
      }
      return -28;
    } catch (e) {
    if (typeof FS == 'undefined' || !(e.name === 'ErrnoError')) throw e;
    return -e.errno;
  }
  ;
  }

  
  function ___syscall_fstat64(fd, buf) {
    buf = bigintToI53Checked(buf);
  
  
  try {
  
      return SYSCALLS.writeStat(buf, FS.fstat(fd));
    } catch (e) {
    if (typeof FS == 'undefined' || !(e.name === 'ErrnoError')) throw e;
    return -e.errno;
  }
  ;
  }

  function ___syscall_ftruncate64(fd, length) {
    length = bigintToI53Checked(length);
  
  
  try {
  
      if (isNaN(length)) return -22;
      FS.ftruncate(fd, length);
      return 0;
    } catch (e) {
    if (typeof FS == 'undefined' || !(e.name === 'ErrnoError')) throw e;
    return -e.errno;
  }
  ;
  }

  
  
  var stringToUTF8 = (str, outPtr, maxBytesToWrite) => {
      assert(typeof maxBytesToWrite == 'number', 'stringToUTF8 requires a third parameter that specifies the length of the output buffer');
      return stringToUTF8Array(str, HEAPU8, outPtr, maxBytesToWrite);
    };
  
  function ___syscall_getcwd(buf, size) {
    buf = bigintToI53Checked(buf);
    size = bigintToI53Checked(size);
  
  
  try {
  
      if (!size) return -28;
      var cwd = FS.cwd();
      var cwdLengthInBytes = lengthBytesUTF8(cwd) + 1;
      if (size < cwdLengthInBytes) return -68;
      stringToUTF8(cwd, buf, size);
      return cwdLengthInBytes;
    } catch (e) {
    if (typeof FS == 'undefined' || !(e.name === 'ErrnoError')) throw e;
    return -e.errno;
  }
  ;
  }

  
  
  
  
  
  function ___syscall_getdents64(fd, dirp, count) {
    dirp = bigintToI53Checked(dirp);
    count = bigintToI53Checked(count);
  
  
  try {
  
      var stream = SYSCALLS.getStreamFromFD(fd)
      stream.getdents ||= FS.readdir(stream.path);
  
      var struct_size = 280;
      var pos = 0;
      var off = FS.llseek(stream, 0, 1);
  
      var startIdx = Math.floor(off / struct_size);
      var endIdx = Math.min(stream.getdents.length, startIdx + Math.floor(count/struct_size))
      for (var idx = startIdx; idx < endIdx; idx++) {
        var id;
        var type;
        var name = stream.getdents[idx];
        if (name === '.') {
          id = stream.node.id;
          type = 4;
        }
        else if (name === '..') {
          var lookup = FS.lookupPath(stream.path, { parent: true });
          id = lookup.node.id;
          type = 4;
        }
        else {
          var child;
          try {
            child = FS.lookupNode(stream.node, name);
          } catch (e) {
            // If the entry is not a directory, file, or symlink, nodefs
            // lookupNode will raise EINVAL. Skip these and continue.
            if (e?.errno === 28) {
              continue;
            }
            throw e;
          }
          id = child.id;
          type = FS.isChrdev(child.mode) ? 2 : // character device.
                 FS.isDir(child.mode) ? 4 :    // directory
                 FS.isLink(child.mode) ? 10 :   // symbolic link.
                 8;                            // regular file.
        }
        assert(id);
        HEAP64[((dirp + pos)/8)] = BigInt(id);
        HEAP64[(((dirp + pos)+(8))/8)] = BigInt((idx + 1) * struct_size);
        HEAP16[(((dirp + pos)+(16))/2)] = 280;
        HEAP8[(dirp + pos)+(18)] = type;
        stringToUTF8(name, dirp + pos + 19, 256);
        pos += struct_size;
      }
      FS.llseek(stream, idx * struct_size, 0);
      return pos;
    } catch (e) {
    if (typeof FS == 'undefined' || !(e.name === 'ErrnoError')) throw e;
    return -e.errno;
  }
  ;
  }

  
  
  
  
  
  function ___syscall_ioctl(fd, op, varargs) {
    varargs = bigintToI53Checked(varargs);
  
  
  SYSCALLS.varargs = varargs;
  try {
  
      var stream = SYSCALLS.getStreamFromFD(fd);
      switch (op) {
        case 21509: {
          if (!stream.tty) return -59;
          return 0;
        }
        case 21505: {
          if (!stream.tty) return -59;
          if (stream.tty.ops.ioctl_tcgets) {
            var termios = stream.tty.ops.ioctl_tcgets(stream);
            var argp = syscallGetVarargP();
            HEAP32[((argp)/4)] = termios.c_iflag || 0;
            HEAP32[(((argp)+(4))/4)] = termios.c_oflag || 0;
            HEAP32[(((argp)+(8))/4)] = termios.c_cflag || 0;
            HEAP32[(((argp)+(12))/4)] = termios.c_lflag || 0;
            for (var i = 0; i < 32; i++) {
              HEAP8[(argp + i)+(17)] = termios.c_cc[i] || 0;
            }
            return 0;
          }
          return 0;
        }
        case 21510:
        case 21511:
        case 21512: {
          if (!stream.tty) return -59;
          return 0; // no-op, not actually adjusting terminal settings
        }
        case 21506:
        case 21507:
        case 21508: {
          if (!stream.tty) return -59;
          if (stream.tty.ops.ioctl_tcsets) {
            var argp = syscallGetVarargP();
            var c_iflag = HEAP32[((argp)/4)];
            var c_oflag = HEAP32[(((argp)+(4))/4)];
            var c_cflag = HEAP32[(((argp)+(8))/4)];
            var c_lflag = HEAP32[(((argp)+(12))/4)];
            var c_cc = []
            for (var i = 0; i < 32; i++) {
              c_cc.push(HEAP8[(argp + i)+(17)]);
            }
            return stream.tty.ops.ioctl_tcsets(stream.tty, op, { c_iflag, c_oflag, c_cflag, c_lflag, c_cc });
          }
          return 0; // no-op, not actually adjusting terminal settings
        }
        case 21519: {
          if (!stream.tty) return -59;
          var argp = syscallGetVarargP();
          HEAP32[((argp)/4)] = 0;
          return 0;
        }
        case 21520: {
          if (!stream.tty) return -59;
          return -28; // not supported
        }
        case 21537:
        case 21531: {
          var argp = syscallGetVarargP();
          return FS.ioctl(stream, op, argp);
        }
        case 21523: {
          // TODO: in theory we should write to the winsize struct that gets
          // passed in, but for now musl doesn't read anything on it
          if (!stream.tty) return -59;
          if (stream.tty.ops.ioctl_tiocgwinsz) {
            var winsize = stream.tty.ops.ioctl_tiocgwinsz(stream.tty);
            var argp = syscallGetVarargP();
            HEAP16[((argp)/2)] = winsize[0];
            HEAP16[(((argp)+(2))/2)] = winsize[1];
          }
          return 0;
        }
        case 21524: {
          // TODO: technically, this ioctl call should change the window size.
          // but, since emscripten doesn't have any concept of a terminal window
          // yet, we'll just silently throw it away as we do TIOCGWINSZ
          if (!stream.tty) return -59;
          return 0;
        }
        case 21515: {
          if (!stream.tty) return -59;
          return 0;
        }
        default: return -28; // not supported
      }
    } catch (e) {
    if (typeof FS == 'undefined' || !(e.name === 'ErrnoError')) throw e;
    return -e.errno;
  }
  ;
  }

  
  function ___syscall_lstat64(path, buf) {
    path = bigintToI53Checked(path);
    buf = bigintToI53Checked(buf);
  
  
  try {
  
      path = SYSCALLS.getStr(path);
      return SYSCALLS.writeStat(buf, FS.lstat(path));
    } catch (e) {
    if (typeof FS == 'undefined' || !(e.name === 'ErrnoError')) throw e;
    return -e.errno;
  }
  ;
  }

  
  function ___syscall_newfstatat(dirfd, path, buf, flags) {
    path = bigintToI53Checked(path);
    buf = bigintToI53Checked(buf);
  
  
  try {
  
      path = SYSCALLS.getStr(path);
      var nofollow = flags & 256;
      var allowEmpty = flags & 4096;
      flags = flags & (~6400);
      assert(!flags, `unknown flags in __syscall_newfstatat: ${flags}`);
      path = SYSCALLS.calculateAt(dirfd, path, allowEmpty);
      return SYSCALLS.writeStat(buf, nofollow ? FS.lstat(path) : FS.stat(path));
    } catch (e) {
    if (typeof FS == 'undefined' || !(e.name === 'ErrnoError')) throw e;
    return -e.errno;
  }
  ;
  }

  
  
  function ___syscall_openat(dirfd, path, flags, varargs) {
    path = bigintToI53Checked(path);
    varargs = bigintToI53Checked(varargs);
  
  
  SYSCALLS.varargs = varargs;
  try {
  
      path = SYSCALLS.getStr(path);
      path = SYSCALLS.calculateAt(dirfd, path);
      var mode = varargs ? syscallGetVarargI() : 0;
      if (flags & 64) {
        mode &= ~SYSCALLS.currentUmask;
      }
      return FS.open(path, flags, mode).fd;
    } catch (e) {
    if (typeof FS == 'undefined' || !(e.name === 'ErrnoError')) throw e;
    return -e.errno;
  }
  ;
  }

  
  function ___syscall_rmdir(path) {
    path = bigintToI53Checked(path);
  
  
  try {
  
      path = SYSCALLS.getStr(path);
      FS.rmdir(path);
      return 0;
    } catch (e) {
    if (typeof FS == 'undefined' || !(e.name === 'ErrnoError')) throw e;
    return -e.errno;
  }
  ;
  }

  
  function ___syscall_stat64(path, buf) {
    path = bigintToI53Checked(path);
    buf = bigintToI53Checked(buf);
  
  
  try {
  
      path = SYSCALLS.getStr(path);
      return SYSCALLS.writeStat(buf, FS.stat(path));
    } catch (e) {
    if (typeof FS == 'undefined' || !(e.name === 'ErrnoError')) throw e;
    return -e.errno;
  }
  ;
  }

  
  function ___syscall_unlinkat(dirfd, path, flags) {
    path = bigintToI53Checked(path);
  
  
  try {
  
      path = SYSCALLS.getStr(path);
      path = SYSCALLS.calculateAt(dirfd, path);
      if (!flags) {
        FS.unlink(path);
      } else if (flags === 512) {
        FS.rmdir(path);
      } else {
        return -28;
      }
      return 0;
    } catch (e) {
    if (typeof FS == 'undefined' || !(e.name === 'ErrnoError')) throw e;
    return -e.errno;
  }
  ;
  }

  var getCppExceptionTag = () => ___cpp_exception;
  
  
  var getCppExceptionThrownObjectFromWebAssemblyException = (ex) => {
      // In Wasm EH, the value extracted from WebAssembly.Exception is a pointer
      // to the unwind header. Convert it to the actual thrown value.
      var unwind_header = ex.getArg(getCppExceptionTag(), 0);
      return ___thrown_object_from_unwind_exception(unwind_header);
    };
  
  
  
  var stackSave = () => _emscripten_stack_get_current();
  
  var stackRestore = (val) => __emscripten_stack_restore(val);
  
  var stackAlloc = (sz) => __emscripten_stack_alloc(sz);
  
  
  var getExceptionMessageCommon = (ptr) => {
      var sp = stackSave();
      var type_addr_addr = stackAlloc(8);
      var message_addr_addr = stackAlloc(8);
      ___get_exception_message(ptr, type_addr_addr, message_addr_addr);
      var type_addr = Number(HEAPU64[((type_addr_addr)/8)]);
      var message_addr = Number(HEAPU64[((message_addr_addr)/8)]);
      var type = UTF8ToString(type_addr);
      _free(type_addr);
      var message;
      if (message_addr) {
        message = UTF8ToString(message_addr);
        _free(message_addr);
      }
      stackRestore(sp);
      return [type, message];
    };
  var getExceptionMessage = (ex) => {
      var ptr = getCppExceptionThrownObjectFromWebAssemblyException(ex);
      return getExceptionMessageCommon(ptr);
    };
  
  
  var decrementExceptionRefcount = (ex) => {
      var ptr = getCppExceptionThrownObjectFromWebAssemblyException(ex);
      ___cxa_decrement_exception_refcount(ptr);
    };
  
  
  var incrementExceptionRefcount = (ex) => {
      var ptr = getCppExceptionThrownObjectFromWebAssemblyException(ex);
      ___cxa_increment_exception_refcount(ptr);
    };
  var ___throw_exception_with_stack_trace = (ex) => {
      var e = new WebAssembly.Exception(getCppExceptionTag(), [ex], {traceStack: true});
      e.message = getExceptionMessage(e);
      throw e;
    };

  var __abort_js = () =>
      abort('native code called abort()');

  var isLeapYear = (year) => year%4 === 0 && (year%100 !== 0 || year%400 === 0);
  
  var MONTH_DAYS_LEAP_CUMULATIVE = [0,31,60,91,121,152,182,213,244,274,305,335];
  
  var MONTH_DAYS_REGULAR_CUMULATIVE = [0,31,59,90,120,151,181,212,243,273,304,334];
  var ydayFromDate = (date) => {
      var leap = isLeapYear(date.getFullYear());
      var monthDaysCumulative = (leap ? MONTH_DAYS_LEAP_CUMULATIVE : MONTH_DAYS_REGULAR_CUMULATIVE);
      var yday = monthDaysCumulative[date.getMonth()] + date.getDate() - 1; // -1 since it's days since Jan 1
  
      return yday;
    };
  
  
  
  function __localtime_js(time, tmPtr) {
    time = bigintToI53Checked(time);
    tmPtr = bigintToI53Checked(tmPtr);
  
  
      var date = new Date(time*1000);
      if (isNaN(date.getTime())) {
        return 1;
      }
      HEAP32[((tmPtr)/4)] = date.getSeconds();
      HEAP32[(((tmPtr)+(4))/4)] = date.getMinutes();
      HEAP32[(((tmPtr)+(8))/4)] = date.getHours();
      HEAP32[(((tmPtr)+(12))/4)] = date.getDate();
      HEAP32[(((tmPtr)+(16))/4)] = date.getMonth();
      HEAP32[(((tmPtr)+(20))/4)] = date.getFullYear()-1900;
      HEAP32[(((tmPtr)+(24))/4)] = date.getDay();
  
      var yday = ydayFromDate(date)|0;
      HEAP32[(((tmPtr)+(28))/4)] = yday;
      HEAP64[(((tmPtr)+(40))/8)] = BigInt(-(date.getTimezoneOffset() * 60));
  
      // Attention: DST is in December in South, and some regions don't have DST at all.
      var start = new Date(date.getFullYear(), 0, 1);
      var summerOffset = new Date(date.getFullYear(), 6, 1).getTimezoneOffset();
      var winterOffset = start.getTimezoneOffset();
      var dst = (summerOffset != winterOffset && date.getTimezoneOffset() == Math.min(winterOffset, summerOffset))|0;
      HEAP32[(((tmPtr)+(32))/4)] = dst;
      return 0;
    ;
  }

  
  
  var __mktime_js = function(tmPtr) {
    tmPtr = bigintToI53Checked(tmPtr);
  
  var ret = (() => { 
      var date = new Date(HEAP32[(((tmPtr)+(20))/4)] + 1900,
                          HEAP32[(((tmPtr)+(16))/4)],
                          HEAP32[(((tmPtr)+(12))/4)],
                          HEAP32[(((tmPtr)+(8))/4)],
                          HEAP32[(((tmPtr)+(4))/4)],
                          HEAP32[((tmPtr)/4)],
                          0);
      if (isNaN(date.getTime())) {
        return -1;
      }
  
      // There's an ambiguous hour when the time goes back; the tm_isdst field is
      // used to disambiguate it.  Date() basically guesses, so we fix it up if it
      // guessed wrong, or fill in tm_isdst with the guess if it's -1.
      var dst = HEAP32[(((tmPtr)+(32))/4)];
      var guessedOffset = date.getTimezoneOffset();
      var start = new Date(date.getFullYear(), 0, 1);
      var summerOffset = new Date(date.getFullYear(), 6, 1).getTimezoneOffset();
      var winterOffset = start.getTimezoneOffset();
      var dstOffset = Math.min(winterOffset, summerOffset); // DST is in December in South
      if (dst < 0) {
        // Attention: some regions don't have DST at all.
        dst = Number(summerOffset != winterOffset && dstOffset == guessedOffset);
      } else if ((dst > 0) != (dstOffset == guessedOffset)) {
        var nonDstOffset = Math.max(winterOffset, summerOffset);
        var trueOffset = dst > 0 ? dstOffset : nonDstOffset;
        // Don't try setMinutes(date.getMinutes() + ...) -- it's messed up.
        date.setTime(date.getTime() + (trueOffset - guessedOffset)*60000);
        if (isNaN(date.getTime())) {
          return -1;
        }
      }
  
      HEAP32[(((tmPtr)+(32))/4)] = dst;
      HEAP32[(((tmPtr)+(24))/4)] = date.getDay();
      var yday = ydayFromDate(date)|0;
      HEAP32[(((tmPtr)+(28))/4)] = yday;
      // To match expected behavior, update fields from date
      HEAP32[((tmPtr)/4)] = date.getSeconds();
      HEAP32[(((tmPtr)+(4))/4)] = date.getMinutes();
      HEAP32[(((tmPtr)+(8))/4)] = date.getHours();
      HEAP32[(((tmPtr)+(12))/4)] = date.getDate();
      HEAP32[(((tmPtr)+(16))/4)] = date.getMonth();
      HEAP32[(((tmPtr)+(20))/4)] = date.getYear();
  
      // Return time in seconds
      return date.getTime() / 1000;
     })();
  return BigInt(ret);
  };

  
  
  
  
  
  
  
  function __mmap_js(len, prot, flags, fd, offset, allocated, addr) {
    len = bigintToI53Checked(len);
    offset = bigintToI53Checked(offset);
    allocated = bigintToI53Checked(allocated);
    addr = bigintToI53Checked(addr);
  
  
  try {
  
      // musl's mmap doesn't allow values over a certain limit
      // see OFF_MASK in mmap.c.
      assert(!isNaN(offset));
      var stream = SYSCALLS.getStreamFromFD(fd);
      var res = FS.mmap(stream, len, offset, prot, flags);
      var ptr = res.ptr;
      HEAP32[((allocated)/4)] = res.allocated;
      HEAPU64[((addr)/8)] = BigInt(ptr);
      return 0;
    } catch (e) {
    if (typeof FS == 'undefined' || !(e.name === 'ErrnoError')) throw e;
    return -e.errno;
  }
  ;
  }

  
  function __munmap_js(addr, len, prot, flags, fd, offset) {
    addr = bigintToI53Checked(addr);
    len = bigintToI53Checked(len);
    offset = bigintToI53Checked(offset);
  
  
  try {
  
      var stream = SYSCALLS.getStreamFromFD(fd);
      if (prot & 2) {
        SYSCALLS.doMsync(addr, stream, len, flags, offset);
      }
    } catch (e) {
    if (typeof FS == 'undefined' || !(e.name === 'ErrnoError')) throw e;
    return -e.errno;
  }
  ;
  }

  
  
  
  
  var __tzset_js = function(timezone, daylight, std_name, dst_name) {
    timezone = bigintToI53Checked(timezone);
    daylight = bigintToI53Checked(daylight);
    std_name = bigintToI53Checked(std_name);
    dst_name = bigintToI53Checked(dst_name);
  
  
      // TODO: Use (malleable) environment variables instead of system settings.
      var currentYear = new Date().getFullYear();
      var winter = new Date(currentYear, 0, 1);
      var summer = new Date(currentYear, 6, 1);
      var winterOffset = winter.getTimezoneOffset();
      var summerOffset = summer.getTimezoneOffset();
  
      // Local standard timezone offset. Local standard time is not adjusted for
      // daylight savings.  This code uses the fact that getTimezoneOffset returns
      // a greater value during Standard Time versus Daylight Saving Time (DST).
      // Thus it determines the expected output during Standard Time, and it
      // compares whether the output of the given date the same (Standard) or less
      // (DST).
      var stdTimezoneOffset = Math.max(winterOffset, summerOffset);
  
      // timezone is specified as seconds west of UTC ("The external variable
      // `timezone` shall be set to the difference, in seconds, between
      // Coordinated Universal Time (UTC) and local standard time."), the same
      // as returned by stdTimezoneOffset.
      // See http://pubs.opengroup.org/onlinepubs/009695399/functions/tzset.html
      HEAPU64[((timezone)/8)] = BigInt(stdTimezoneOffset * 60);
  
      HEAP32[((daylight)/4)] = Number(winterOffset != summerOffset);
  
      var extractZone = (timezoneOffset) => {
        // Why inverse sign?
        // Read here https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Date/getTimezoneOffset
        var sign = timezoneOffset >= 0 ? '-' : '+';
  
        var absOffset = Math.abs(timezoneOffset)
        var hours = String(Math.floor(absOffset / 60)).padStart(2, '0');
        var minutes = String(absOffset % 60).padStart(2, '0');
  
        return `UTC${sign}${hours}${minutes}`;
      }
  
      var winterName = extractZone(winterOffset);
      var summerName = extractZone(summerOffset);
      assert(winterName);
      assert(summerName);
      assert(lengthBytesUTF8(winterName) <= 16, `timezone name truncated to fit in TZNAME_MAX (${winterName})`);
      assert(lengthBytesUTF8(summerName) <= 16, `timezone name truncated to fit in TZNAME_MAX (${summerName})`);
      if (summerOffset < winterOffset) {
        // Northern hemisphere
        stringToUTF8(winterName, std_name, 17);
        stringToUTF8(summerName, dst_name, 17);
      } else {
        stringToUTF8(winterName, dst_name, 17);
        stringToUTF8(summerName, std_name, 17);
      }
    ;
  };

  var _emscripten_get_now = () => performance.now();
  
  var _emscripten_date_now = () => Date.now();
  
  var nowIsMonotonic = 1;
  
  var checkWasiClock = (clock_id) => clock_id >= 0 && clock_id <= 3;
  
  
  function _clock_time_get(clk_id, ignored_precision, ptime) {
    ignored_precision = bigintToI53Checked(ignored_precision);
    ptime = bigintToI53Checked(ptime);
  
  
      if (!checkWasiClock(clk_id)) {
        return 28;
      }
      var now;
      // all wasi clocks but realtime are monotonic
      if (clk_id === 0) {
        now = _emscripten_date_now();
      } else if (nowIsMonotonic) {
        now = _emscripten_get_now();
      } else {
        return 52;
      }
      // "now" is in ms, and wasi times are in ns.
      var nsec = Math.round(now * 1000 * 1000);
      HEAP64[((ptime)/8)] = BigInt(nsec);
      return 0;
    ;
  }


  var getHeapMax = () =>
      17179869184;
  
  var _emscripten_get_heap_max = () => BigInt(getHeapMax());;


  var _emscripten_has_asyncify = () => 2;

  
  
  var growMemory = (size) => {
      var oldHeapSize = wasmMemory.buffer.byteLength;
      var pages = ((size - oldHeapSize + 65535) / 65536) | 0;
      try {
        // round size grow request up to wasm page size (fixed 64KB per spec)
        wasmMemory.grow(BigInt(pages)); // .grow() takes a delta compared to the previous size
        updateMemoryViews();
        return 1 /*success*/;
      } catch(e) {
        err(`growMemory: Attempted to grow heap from ${oldHeapSize} bytes to ${size} bytes, but got error: ${e}`);
      }
      // implicit 0 return to save code size (caller will cast 'undefined' into 0
      // anyhow)
    };
  
  
  function _emscripten_resize_heap(requestedSize) {
    requestedSize = bigintToI53Checked(requestedSize);
  
  
      var oldSize = HEAPU8.length;
      // With multithreaded builds, races can happen (another thread might increase the size
      // in between), so return a failure, and let the caller retry.
      assert(requestedSize > oldSize);
  
      // Memory resize rules:
      // 1.  Always increase heap size to at least the requested size, rounded up
      //     to next page multiple.
      // 2a. If MEMORY_GROWTH_LINEAR_STEP == -1, excessively resize the heap
      //     geometrically: increase the heap size according to
      //     MEMORY_GROWTH_GEOMETRIC_STEP factor (default +20%), At most
      //     overreserve by MEMORY_GROWTH_GEOMETRIC_CAP bytes (default 96MB).
      // 2b. If MEMORY_GROWTH_LINEAR_STEP != -1, excessively resize the heap
      //     linearly: increase the heap size by at least
      //     MEMORY_GROWTH_LINEAR_STEP bytes.
      // 3.  Max size for the heap is capped at 2048MB-WASM_PAGE_SIZE, or by
      //     MAXIMUM_MEMORY, or by ASAN limit, depending on which is smallest
      // 4.  If we were unable to allocate as much memory, it may be due to
      //     over-eager decision to excessively reserve due to (3) above.
      //     Hence if an allocation fails, cut down on the amount of excess
      //     growth, in an attempt to succeed to perform a smaller allocation.
  
      // A limit is set for how much we can grow. We should not exceed that
      // (the wasm binary specifies it, so if we tried, we'd fail anyhow).
      var maxHeapSize = getHeapMax();
      if (requestedSize > maxHeapSize) {
        err(`Cannot enlarge memory, requested ${requestedSize} bytes, but the limit is ${maxHeapSize} bytes!`);
        return false;
      }
  
      // Loop through potential heap size increases. If we attempt a too eager
      // reservation that fails, cut down on the attempted size and reserve a
      // smaller bump instead. (max 3 times, chosen somewhat arbitrarily)
      for (var cutDown = 1; cutDown <= 4; cutDown *= 2) {
        var overGrownHeapSize = oldSize * (1 + 0.2 / cutDown); // ensure geometric growth
        // but limit overreserving (default to capping at +96MB overgrowth at most)
        overGrownHeapSize = Math.min(overGrownHeapSize, requestedSize + 100663296 );
  
        var newSize = Math.min(maxHeapSize, alignMemory(Math.max(requestedSize, overGrownHeapSize), 65536));
  
        var replacement = growMemory(newSize);
        if (replacement) {
  
          return true;
        }
      }
      err(`Failed to grow the heap from ${oldSize} bytes to ${newSize} bytes, not enough memory!`);
      return false;
    ;
  }

  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  var stringToUTF8OnStack = (str) => {
      var size = lengthBytesUTF8(str) + 1;
      var ret = stackAlloc(size);
      stringToUTF8(str, ret, size);
      return ret;
    };
  
  
  
  
  var readI53FromI64 = (ptr) => {
      return HEAPU32[((ptr)/4)] + HEAP32[(((ptr)+(4))/4)] * 4294967296;
    };
  
  var readI53FromU64 = (ptr) => {
      return HEAPU32[((ptr)/4)] + HEAPU32[(((ptr)+(4))/4)] * 4294967296;
    };
  
  var writeI53ToI64 = (ptr, num) => {
      HEAPU32[((ptr)/4)] = num;
      var lower = HEAPU32[((ptr)/4)];
      HEAPU32[(((ptr)+(4))/4)] = (num - lower)/4294967296;
      var deserialized = (num >= 0) ? readI53FromU64(ptr) : readI53FromI64(ptr);
      var offset = ((ptr)/4);
      if (deserialized != num) warnOnce(`writeI53ToI64() out of range: serialized JS Number ${num} to Wasm heap as bytes lo=${ptrToString(HEAPU32[offset])}, hi=${ptrToString(HEAPU32[offset+1])}, which deserializes back to ${deserialized} instead!`);
    };
  
  
  
  var stringToNewUTF8 = (str) => {
      var size = lengthBytesUTF8(str) + 1;
      var ret = _malloc(size);
      if (ret) stringToUTF8(str, ret, size);
      return ret;
    };
  
  
  
  
  var wasmTableMirror = [];
  
  
  var getWasmTableEntry = (funcPtr) => {
      // Function pointers should show up as numbers, even under wasm64, but
      // we still have some places where bigint values can flow here.
      // https://github.com/emscripten-core/emscripten/issues/18200
      funcPtr = Number(funcPtr);
      var func = wasmTableMirror[funcPtr];
      if (!func) {
        /** @suppress {checkTypes} */
        wasmTableMirror[funcPtr] = func = wasmTable.get(BigInt(funcPtr));
        if (Asyncify.isAsyncExport(func)) {
          wasmTableMirror[funcPtr] = func = Asyncify.makeAsyncFunction(func);
        }
      }
      return func;
    };
  
  
  
  
  /** @type {!Float32Array} */
  var HEAPF32;
  
  /** @type {!Float64Array} */
  var HEAPF64;
  
  var WebGPU = {
  Internals:{
  jsObjects:[],
  jsObjectInsert:(ptr, jsObject) => {
          
          WebGPU.Internals.jsObjects[ptr] = jsObject;
        },
  bufferOnUnmaps:[],
  futures:[],
  futureInsert:(futureId, promise) => {
          WebGPU.Internals.futures[futureId] =
            new Promise((resolve) => promise.finally(() => {
              delete WebGPU.Internals.futures[futureId];
              resolve(futureId);
            }));
        },
  },
  getJsObject:(ptr) => {
        if (!ptr) return undefined;
        
        assert(ptr in WebGPU.Internals.jsObjects);
        return WebGPU.Internals.jsObjects[ptr];
      },
  importJsAdapter:(obj, parentPtr = 0) => {
            var ptr = _emwgpuCreateAdapter(parentPtr);
            WebGPU.Internals.jsObjects[ptr] = obj;
            return ptr;
          },
  importJsBindGroup:(obj, parentPtr = 0) => {
            var ptr = _emwgpuCreateBindGroup(parentPtr);
            WebGPU.Internals.jsObjects[ptr] = obj;
            return ptr;
          },
  importJsBindGroupLayout:(obj, parentPtr = 0) => {
            var ptr = _emwgpuCreateBindGroupLayout(parentPtr);
            WebGPU.Internals.jsObjects[ptr] = obj;
            return ptr;
          },
  importJsBuffer:(buffer, parentPtr = 0) => {
        // At the moment, we do not allow importing pending buffers.
        assert(buffer.mapState === "unmapped");
        var bufferPtr = _emwgpuImportBuffer(parentPtr);
        WebGPU.Internals.jsObjectInsert(bufferPtr, buffer);
        return bufferPtr;
      },
  importJsCommandBuffer:(obj, parentPtr = 0) => {
            var ptr = _emwgpuCreateCommandBuffer(parentPtr);
            WebGPU.Internals.jsObjects[ptr] = obj;
            return ptr;
          },
  importJsCommandEncoder:(obj, parentPtr = 0) => {
            var ptr = _emwgpuCreateCommandEncoder(parentPtr);
            WebGPU.Internals.jsObjects[ptr] = obj;
            return ptr;
          },
  importJsComputePassEncoder:(obj, parentPtr = 0) => {
            var ptr = _emwgpuCreateComputePassEncoder(parentPtr);
            WebGPU.Internals.jsObjects[ptr] = obj;
            return ptr;
          },
  importJsComputePipeline:(obj, parentPtr = 0) => {
            var ptr = _emwgpuCreateComputePipeline(parentPtr);
            WebGPU.Internals.jsObjects[ptr] = obj;
            return ptr;
          },
  importJsDevice:(device, parentPtr = 0) => {
        var queuePtr = _emwgpuCreateQueue(parentPtr);
        var devicePtr = _emwgpuCreateDevice(parentPtr, queuePtr);
        WebGPU.Internals.jsObjectInsert(queuePtr, device.queue);
        WebGPU.Internals.jsObjectInsert(devicePtr, device);
        return devicePtr;
      },
  importJsExternalTexture:(obj, parentPtr = 0) => {
            var ptr = _emwgpuCreateExternalTexture(parentPtr);
            WebGPU.Internals.jsObjects[ptr] = obj;
            return ptr;
          },
  importJsPipelineLayout:(obj, parentPtr = 0) => {
            var ptr = _emwgpuCreatePipelineLayout(parentPtr);
            WebGPU.Internals.jsObjects[ptr] = obj;
            return ptr;
          },
  importJsQuerySet:(obj, parentPtr = 0) => {
            var ptr = _emwgpuCreateQuerySet(parentPtr);
            WebGPU.Internals.jsObjects[ptr] = obj;
            return ptr;
          },
  importJsQueue:(obj, parentPtr = 0) => {
            var ptr = _emwgpuCreateQueue(parentPtr);
            WebGPU.Internals.jsObjects[ptr] = obj;
            return ptr;
          },
  importJsRenderBundle:(obj, parentPtr = 0) => {
            var ptr = _emwgpuCreateRenderBundle(parentPtr);
            WebGPU.Internals.jsObjects[ptr] = obj;
            return ptr;
          },
  importJsRenderBundleEncoder:(obj, parentPtr = 0) => {
            var ptr = _emwgpuCreateRenderBundleEncoder(parentPtr);
            WebGPU.Internals.jsObjects[ptr] = obj;
            return ptr;
          },
  importJsRenderPassEncoder:(obj, parentPtr = 0) => {
            var ptr = _emwgpuCreateRenderPassEncoder(parentPtr);
            WebGPU.Internals.jsObjects[ptr] = obj;
            return ptr;
          },
  importJsRenderPipeline:(obj, parentPtr = 0) => {
            var ptr = _emwgpuCreateRenderPipeline(parentPtr);
            WebGPU.Internals.jsObjects[ptr] = obj;
            return ptr;
          },
  importJsSampler:(obj, parentPtr = 0) => {
            var ptr = _emwgpuCreateSampler(parentPtr);
            WebGPU.Internals.jsObjects[ptr] = obj;
            return ptr;
          },
  importJsShaderModule:(obj, parentPtr = 0) => {
            var ptr = _emwgpuCreateShaderModule(parentPtr);
            WebGPU.Internals.jsObjects[ptr] = obj;
            return ptr;
          },
  importJsSurface:(obj, parentPtr = 0) => {
            var ptr = _emwgpuCreateSurface(parentPtr);
            WebGPU.Internals.jsObjects[ptr] = obj;
            return ptr;
          },
  importJsTexture:(obj, parentPtr = 0) => {
            var ptr = _emwgpuCreateTexture(parentPtr);
            WebGPU.Internals.jsObjects[ptr] = obj;
            return ptr;
          },
  importJsTextureView:(obj, parentPtr = 0) => {
            var ptr = _emwgpuCreateTextureView(parentPtr);
            WebGPU.Internals.jsObjects[ptr] = obj;
            return ptr;
          },
  errorCallback:(callback, type, message, userdata) => {
        var sp = stackSave();
        var messagePtr = stringToUTF8OnStack(message);
        ((a1, a2, a3) => getWasmTableEntry(callback).call(null, a1, BigInt(a2), BigInt(a3)))(type, BigInt(messagePtr), userdata);
        stackRestore(sp);
      },
  iterateExtensions:(root, handlers) => {
        assert(root);
        for (var ptr = Number(HEAPU64[((root)/8)]); ptr;
                 ptr = Number(HEAPU64[((ptr)/8)])) {
          var sType = HEAP32[(((ptr)+(8))/4)];
          // This will crash if there's no handler indicating either a bogus
          // sType, or one we haven't implemented yet.
          var handler = handlers[sType](ptr);
        }
      },
  setStringView:(ptr, data, length) => {
        HEAPU64[((ptr)/8)] = BigInt(data);
        HEAPU64[(((ptr)+(8))/8)] = BigInt(length);
      },
  makeStringFromStringView:(stringViewPtr) => {
        var ptr = Number(HEAPU64[((stringViewPtr)/8)]);
        var length = Number(HEAPU64[(((stringViewPtr)+(8))/8)]);
        // UTF8ToString stops at the first null terminator character in the
        // string regardless of the length.
        return UTF8ToString(ptr, length);
      },
  makeStringFromOptionalStringView:(stringViewPtr) => {
        var ptr = Number(HEAPU64[((stringViewPtr)/8)]);
        var length = Number(HEAPU64[(((stringViewPtr)+(8))/8)]);
        // If we don't have a valid string pointer, just return undefined when
        // optional.
        if (!ptr) {
          if (length === 0) {
            return "";
          }
          return undefined;
        }
        // UTF8ToString stops at the first null terminator character in the
        // string regardless of the length.
        return UTF8ToString(ptr, length);
      },
  makeColor:(ptr) => {
        return {
          "r": HEAPF64[((ptr)/8)],
          "g": HEAPF64[(((ptr)+(8))/8)],
          "b": HEAPF64[(((ptr)+(16))/8)],
          "a": HEAPF64[(((ptr)+(24))/8)],
        };
      },
  makeExtent3D:(ptr) => {
        return {
          "width": HEAPU32[((ptr)/4)],
          "height": HEAPU32[(((ptr)+(4))/4)],
          "depthOrArrayLayers": HEAPU32[(((ptr)+(8))/4)],
        };
      },
  makeOrigin3D:(ptr) => {
        return {
          "x": HEAPU32[((ptr)/4)],
          "y": HEAPU32[(((ptr)+(4))/4)],
          "z": HEAPU32[(((ptr)+(8))/4)],
        };
      },
  makeTexelCopyTextureInfo:(ptr) => {
        assert(ptr);
        return {
          "texture": WebGPU.getJsObject(
            Number(HEAPU64[((ptr)/8)])),
          "mipLevel": HEAPU32[(((ptr)+(8))/4)],
          "origin": WebGPU.makeOrigin3D(ptr + 12),
          "aspect": WebGPU.TextureAspect[HEAP32[(((ptr)+(24))/4)]],
        };
      },
  makeTexelCopyBufferLayout:(ptr) => {
        var bytesPerRow = HEAPU32[(((ptr)+(8))/4)];
        var rowsPerImage = HEAPU32[(((ptr)+(12))/4)];
        return {
          "offset": readI53FromI64(ptr),
          "bytesPerRow": bytesPerRow === 4294967295 ? undefined : bytesPerRow,
          "rowsPerImage": rowsPerImage === 4294967295 ? undefined : rowsPerImage,
        };
      },
  makeTexelCopyBufferInfo:(ptr) => {
        assert(ptr);
        var layoutPtr = ptr + 0;
        var bufferCopyView = WebGPU.makeTexelCopyBufferLayout(layoutPtr);
        bufferCopyView["buffer"] = WebGPU.getJsObject(
          Number(HEAPU64[(((ptr)+(16))/8)]));
        return bufferCopyView;
      },
  makePassTimestampWrites:(ptr) => {
        if (ptr === 0) return undefined;
        return {
          "querySet": WebGPU.getJsObject(
            Number(HEAPU64[(((ptr)+(8))/8)])),
          "beginningOfPassWriteIndex": HEAPU32[(((ptr)+(16))/4)],
          "endOfPassWriteIndex": HEAPU32[(((ptr)+(20))/4)],
        };
      },
  makePipelineConstants:(constantCount, constantsPtr) => {
        if (!constantCount) return;
        var constants = {};
        for (var i = 0; i < constantCount; ++i) {
          var entryPtr = constantsPtr + 32 * i;
          var key = WebGPU.makeStringFromStringView(entryPtr + 8);
          constants[key] = HEAPF64[(((entryPtr)+(24))/8)];
        }
        return constants;
      },
  makePipelineLayout:(layoutPtr) => {
        if (!layoutPtr) return 'auto';
        return WebGPU.getJsObject(layoutPtr);
      },
  makeComputeState:(ptr) => {
        if (!ptr) return undefined;
        assert(ptr);assert(Number(HEAPU64[((ptr)/8)]) === 0);
        var desc = {
          "module": WebGPU.getJsObject(
            Number(HEAPU64[(((ptr)+(8))/8)])),
          "constants": WebGPU.makePipelineConstants(
            Number(HEAPU64[(((ptr)+(32))/8)]),
            Number(HEAPU64[(((ptr)+(40))/8)])),
          "entryPoint": WebGPU.makeStringFromOptionalStringView(
            ptr + 16),
        };
        return desc;
      },
  makeComputePipelineDesc:(descriptor) => {
        assert(descriptor);assert(Number(HEAPU64[((descriptor)/8)]) === 0);
  
        var desc = {
          "label": WebGPU.makeStringFromOptionalStringView(
            descriptor + 8),
          "layout": WebGPU.makePipelineLayout(
            Number(HEAPU64[(((descriptor)+(24))/8)])),
          "compute": WebGPU.makeComputeState(
            descriptor + 32),
        };
        return desc;
      },
  makeRenderPipelineDesc:(descriptor) => {
        assert(descriptor);assert(Number(HEAPU64[((descriptor)/8)]) === 0);
  
        function makePrimitiveState(psPtr) {
          if (!psPtr) return undefined;
          assert(psPtr);assert(Number(HEAPU64[((psPtr)/8)]) === 0);
          return {
            "topology": WebGPU.PrimitiveTopology[HEAP32[(((psPtr)+(8))/4)]],
            "stripIndexFormat": WebGPU.IndexFormat[HEAP32[(((psPtr)+(12))/4)]],
            "frontFace": WebGPU.FrontFace[HEAP32[(((psPtr)+(16))/4)]],
            "cullMode": WebGPU.CullMode[HEAP32[(((psPtr)+(20))/4)]],
            "unclippedDepth": !!(HEAPU32[(((psPtr)+(24))/4)]),
          };
        }
  
        function makeBlendComponent(bdPtr) {
          if (!bdPtr) return undefined;
          return {
            "operation": WebGPU.BlendOperation[HEAP32[((bdPtr)/4)]],
            "srcFactor": WebGPU.BlendFactor[HEAP32[(((bdPtr)+(4))/4)]],
            "dstFactor": WebGPU.BlendFactor[HEAP32[(((bdPtr)+(8))/4)]],
          };
        }
  
        function makeBlendState(bsPtr) {
          if (!bsPtr) return undefined;
          return {
            "alpha": makeBlendComponent(bsPtr + 12),
            "color": makeBlendComponent(bsPtr + 0),
          };
        }
  
        function makeColorState(csPtr) {
          assert(csPtr);assert(Number(HEAPU64[((csPtr)/8)]) === 0);
          var format = WebGPU.TextureFormat[HEAP32[(((csPtr)+(8))/4)]];
          return format ? {
            "format": format,
            "blend": makeBlendState(Number(HEAPU64[(((csPtr)+(16))/8)])),
            "writeMask": HEAPU32[(((csPtr)+(24))/4)],
          } : undefined;
        }
  
        function makeColorStates(count, csArrayPtr) {
          var states = [];
          for (var i = 0; i < count; ++i) {
            states.push(makeColorState(csArrayPtr + 32 * i));
          }
          return states;
        }
  
        function makeStencilStateFace(ssfPtr) {
          assert(ssfPtr);
          return {
            "compare": WebGPU.CompareFunction[HEAP32[((ssfPtr)/4)]],
            "failOp": WebGPU.StencilOperation[HEAP32[(((ssfPtr)+(4))/4)]],
            "depthFailOp": WebGPU.StencilOperation[HEAP32[(((ssfPtr)+(8))/4)]],
            "passOp": WebGPU.StencilOperation[HEAP32[(((ssfPtr)+(12))/4)]],
          };
        }
  
        function makeDepthStencilState(dssPtr) {
          if (!dssPtr) return undefined;
  
          assert(dssPtr);
          return {
            "format": WebGPU.TextureFormat[HEAP32[(((dssPtr)+(8))/4)]],
            "depthWriteEnabled": !!(HEAPU32[(((dssPtr)+(12))/4)]),
            "depthCompare": WebGPU.CompareFunction[HEAP32[(((dssPtr)+(16))/4)]],
            "stencilFront": makeStencilStateFace(dssPtr + 20),
            "stencilBack": makeStencilStateFace(dssPtr + 36),
            "stencilReadMask": HEAPU32[(((dssPtr)+(52))/4)],
            "stencilWriteMask": HEAPU32[(((dssPtr)+(56))/4)],
            "depthBias": HEAP32[(((dssPtr)+(60))/4)],
            "depthBiasSlopeScale": HEAPF32[(((dssPtr)+(64))/4)],
            "depthBiasClamp": HEAPF32[(((dssPtr)+(68))/4)],
          };
        }
  
        function makeVertexAttribute(vaPtr) {
          assert(vaPtr);
          return {
            "format": WebGPU.VertexFormat[HEAP32[(((vaPtr)+(8))/4)]],
            "offset": readI53FromI64((vaPtr)+(16)),
            "shaderLocation": HEAPU32[(((vaPtr)+(24))/4)],
          };
        }
  
        function makeVertexAttributes(count, vaArrayPtr) {
          var vas = [];
          for (var i = 0; i < count; ++i) {
            vas.push(makeVertexAttribute(vaArrayPtr + i * 32));
          }
          return vas;
        }
  
        function makeVertexBuffer(vbPtr) {
          if (!vbPtr) return undefined;
          var stepMode = WebGPU.VertexStepMode[HEAP32[(((vbPtr)+(8))/4)]];
          var attributeCount = Number(HEAPU64[(((vbPtr)+(24))/8)]);
          if (!stepMode && !attributeCount) {
            return null;
          }
          return {
            "arrayStride": readI53FromI64((vbPtr)+(16)),
            "stepMode": stepMode,
            "attributes": makeVertexAttributes(
              attributeCount,
              Number(HEAPU64[(((vbPtr)+(32))/8)])),
          };
        }
  
        function makeVertexBuffers(count, vbArrayPtr) {
          if (!count) return undefined;
  
          var vbs = [];
          for (var i = 0; i < count; ++i) {
            vbs.push(makeVertexBuffer(vbArrayPtr + i * 40));
          }
          return vbs;
        }
  
        function makeVertexState(viPtr) {
          if (!viPtr) return undefined;
          assert(viPtr);assert(Number(HEAPU64[((viPtr)/8)]) === 0);
          var desc = {
            "module": WebGPU.getJsObject(
              Number(HEAPU64[(((viPtr)+(8))/8)])),
            "constants": WebGPU.makePipelineConstants(
              Number(HEAPU64[(((viPtr)+(32))/8)]),
              Number(HEAPU64[(((viPtr)+(40))/8)])),
            "buffers": makeVertexBuffers(
              Number(HEAPU64[(((viPtr)+(48))/8)]),
              Number(HEAPU64[(((viPtr)+(56))/8)])),
            "entryPoint": WebGPU.makeStringFromOptionalStringView(
              viPtr + 16),
            };
          return desc;
        }
  
        function makeMultisampleState(msPtr) {
          if (!msPtr) return undefined;
          assert(msPtr);assert(Number(HEAPU64[((msPtr)/8)]) === 0);
          return {
            "count": HEAPU32[(((msPtr)+(8))/4)],
            "mask": HEAPU32[(((msPtr)+(12))/4)],
            "alphaToCoverageEnabled": !!(HEAPU32[(((msPtr)+(16))/4)]),
          };
        }
  
        function makeFragmentState(fsPtr) {
          if (!fsPtr) return undefined;
          assert(fsPtr);assert(Number(HEAPU64[((fsPtr)/8)]) === 0);
          var desc = {
            "module": WebGPU.getJsObject(
              Number(HEAPU64[(((fsPtr)+(8))/8)])),
            "constants": WebGPU.makePipelineConstants(
              Number(HEAPU64[(((fsPtr)+(32))/8)]),
              Number(HEAPU64[(((fsPtr)+(40))/8)])),
            "targets": makeColorStates(
              Number(HEAPU64[(((fsPtr)+(48))/8)]),
              Number(HEAPU64[(((fsPtr)+(56))/8)])),
            "entryPoint": WebGPU.makeStringFromOptionalStringView(
              fsPtr + 16),
            };
          return desc;
        }
  
        var desc = {
          "label": WebGPU.makeStringFromOptionalStringView(
            descriptor + 8),
          "layout": WebGPU.makePipelineLayout(
            Number(HEAPU64[(((descriptor)+(24))/8)])),
          "vertex": makeVertexState(
            descriptor + 32),
          "primitive": makePrimitiveState(
            descriptor + 96),
          "depthStencil": makeDepthStencilState(
            Number(HEAPU64[(((descriptor)+(128))/8)])),
          "multisample": makeMultisampleState(
            descriptor + 136),
          "fragment": makeFragmentState(
            Number(HEAPU64[(((descriptor)+(160))/8)])),
        };
        return desc;
      },
  fillLimitStruct:(limits, limitsOutPtr) => {
        assert(limitsOutPtr);
        var nextInChainPtr = Number(HEAPU64[((limitsOutPtr)/8)]);
  
        function setLimitValueU32(name, basePtr, limitOffset, fallbackValue = 0) {
          var limitValue = limits[name] ?? fallbackValue;
          HEAPU32[(((basePtr)+(limitOffset))/4)] = limitValue;
        }
        function setLimitValueU64(name, basePtr, limitOffset, fallbackValue = 0) {
          var limitValue = limits[name] ?? fallbackValue;
          // Limits are integer-valued JS `Number`s, so they fit in 'i53'.
          writeI53ToI64((basePtr)+(limitOffset), limitValue);
        }
  
        setLimitValueU32('maxTextureDimension1D',                     limitsOutPtr, 8);
        setLimitValueU32('maxTextureDimension2D',                     limitsOutPtr, 12);
        setLimitValueU32('maxTextureDimension3D',                     limitsOutPtr, 16);
        setLimitValueU32('maxTextureArrayLayers',                     limitsOutPtr, 20);
        setLimitValueU32('maxBindGroups',                             limitsOutPtr, 24);
        setLimitValueU32('maxBindGroupsPlusVertexBuffers',            limitsOutPtr, 28);
        setLimitValueU32('maxBindingsPerBindGroup',                   limitsOutPtr, 32);
        setLimitValueU32('maxDynamicUniformBuffersPerPipelineLayout', limitsOutPtr, 36);
        setLimitValueU32('maxDynamicStorageBuffersPerPipelineLayout', limitsOutPtr, 40);
        setLimitValueU32('maxSampledTexturesPerShaderStage',          limitsOutPtr, 44);
        setLimitValueU32('maxSamplersPerShaderStage',                 limitsOutPtr, 48);
        setLimitValueU32('maxStorageBuffersPerShaderStage',           limitsOutPtr, 52);
        setLimitValueU32('maxStorageTexturesPerShaderStage',          limitsOutPtr, 56);
        setLimitValueU32('maxUniformBuffersPerShaderStage',           limitsOutPtr, 60);
        setLimitValueU32('minUniformBufferOffsetAlignment',           limitsOutPtr, 80);
        setLimitValueU32('minStorageBufferOffsetAlignment',           limitsOutPtr, 84);
        setLimitValueU64('maxUniformBufferBindingSize',               limitsOutPtr, 64);
        setLimitValueU64('maxStorageBufferBindingSize',               limitsOutPtr, 72);
        setLimitValueU32('maxVertexBuffers',                          limitsOutPtr, 88);
        setLimitValueU64('maxBufferSize',                             limitsOutPtr, 96);
        setLimitValueU32('maxVertexAttributes',                       limitsOutPtr, 104);
        setLimitValueU32('maxVertexBufferArrayStride',                limitsOutPtr, 108);
        setLimitValueU32('maxInterStageShaderVariables',              limitsOutPtr, 112);
        setLimitValueU32('maxColorAttachments',                       limitsOutPtr, 116);
        setLimitValueU32('maxColorAttachmentBytesPerSample',          limitsOutPtr, 120);
        setLimitValueU32('maxComputeWorkgroupStorageSize',            limitsOutPtr, 124);
        setLimitValueU32('maxComputeInvocationsPerWorkgroup',         limitsOutPtr, 128);
        setLimitValueU32('maxComputeWorkgroupSizeX',                  limitsOutPtr, 132);
        setLimitValueU32('maxComputeWorkgroupSizeY',                  limitsOutPtr, 136);
        setLimitValueU32('maxComputeWorkgroupSizeZ',                  limitsOutPtr, 140);
        setLimitValueU32('maxComputeWorkgroupsPerDimension',          limitsOutPtr, 144);
        // Note this limit is new and won't be present in all browsers for a while. Fall back to 0.
        setLimitValueU32('maxImmediateSize',                          limitsOutPtr, 148);
  
        if (nextInChainPtr !== 0) {
          var sType = HEAP32[(((nextInChainPtr)+(8))/4)];
          assert(sType === 15);
          assert(0 === Number(HEAPU64[((nextInChainPtr)/8)]));
          var compatibilityModeLimitsPtr = nextInChainPtr;
          assert(compatibilityModeLimitsPtr);assert(Number(HEAPU64[((compatibilityModeLimitsPtr)/8)]) === 0);
  
          // Note these limits are new and won't be present in all browsers for a while. Fall back to exposing the PerShaderStage limit.
          setLimitValueU32('maxStorageBuffersInVertexStage',    compatibilityModeLimitsPtr, 16,    limits.maxStorageBuffersPerShaderStage);
          setLimitValueU32('maxStorageBuffersInFragmentStage',  compatibilityModeLimitsPtr, 24,  limits.maxStorageBuffersPerShaderStage);
          setLimitValueU32('maxStorageTexturesInVertexStage',   compatibilityModeLimitsPtr, 20,   limits.maxStorageTexturesPerShaderStage);
          setLimitValueU32('maxStorageTexturesInFragmentStage', compatibilityModeLimitsPtr, 28, limits.maxStorageTexturesPerShaderStage);
        }
      },
  fillAdapterInfoStruct:(info, infoStruct) => {
        assert(infoStruct);
  
        // Populate subgroup limits.
        HEAPU32[(((infoStruct)+(88))/4)] = info.subgroupMinSize;
        HEAPU32[(((infoStruct)+(92))/4)] = info.subgroupMaxSize;
  
        // Append all the strings together to condense into a single malloc.
        var strs = info.vendor + info.architecture + info.device + info.description;
        var strPtr = stringToNewUTF8(strs);
  
        var vendorLen = lengthBytesUTF8(info.vendor);
        WebGPU.setStringView(infoStruct + 8, strPtr, vendorLen);
        strPtr += vendorLen;
  
        var architectureLen = lengthBytesUTF8(info.architecture);
        WebGPU.setStringView(infoStruct + 24, strPtr, architectureLen);
        strPtr += architectureLen;
  
        var deviceLen = lengthBytesUTF8(info.device);
        WebGPU.setStringView(infoStruct + 40, strPtr, deviceLen);
        strPtr += deviceLen;
  
        var descriptionLen = lengthBytesUTF8(info.description);
        WebGPU.setStringView(infoStruct + 56, strPtr, descriptionLen);
        strPtr += descriptionLen;
  
        HEAP32[(((infoStruct)+(72))/4)] = 2;
        var adapterType = info.isFallbackAdapter ? 3 : 4;
        HEAP32[(((infoStruct)+(76))/4)] = adapterType;
        HEAPU32[(((infoStruct)+(80))/4)] = 0;
        HEAPU32[(((infoStruct)+(84))/4)] = 0;
  
        WebGPU.iterateExtensions(infoStruct, {
          327739: (ext) => {
            let configCount = 0;
            let configsPtr = 0n;
            if (info.subgroupMatrixConfigs) {
              configCount = info.subgroupMatrixConfigs.length;
              configsPtr = _malloc(configCount * 20);
              for (const [i, cfg] of info.subgroupMatrixConfigs.entries()) {
                const ptr = configsPtr + i * 20;
                const componentType = WebGPU.SubgroupMatrixComponentType.indexOf(cfg.componentType);
                const resultComponentType = WebGPU.SubgroupMatrixComponentType.indexOf(cfg.resultComponentType);
                HEAP32[((ptr)/4)] = componentType;
                HEAP32[(((ptr)+(4))/4)] = resultComponentType;
                HEAPU32[(((ptr)+(8))/4)] = cfg.M;
                HEAPU32[(((ptr)+(12))/4)] = cfg.N;
                HEAPU32[(((ptr)+(16))/4)] = cfg.K;
              }
            }
            HEAPU64[(((ext)+(24))/8)] = BigInt(configsPtr);
            HEAPU64[(((ext)+(16))/8)] = BigInt(configCount);
          },
        });
      },
  AddressMode:[,"clamp-to-edge","repeat","mirror-repeat"],
  BlendFactor:[,"zero","one","src","one-minus-src","src-alpha","one-minus-src-alpha","dst","one-minus-dst","dst-alpha","one-minus-dst-alpha","src-alpha-saturated","constant","one-minus-constant","src1","one-minus-src1","src1-alpha","one-minus-src1-alpha"],
  BlendOperation:[,"add","subtract","reverse-subtract","min","max"],
  BufferBindingType:[,,"uniform","storage","read-only-storage"],
  BufferMapState:[,"unmapped","pending","mapped"],
  CompareFunction:[,"never","less","equal","less-equal","greater","not-equal","greater-equal","always"],
  CompilationInfoRequestStatus:[,"success","callback-cancelled"],
  ComponentSwizzle:[,"0","1","r","g","b","a"],
  CompositeAlphaMode:[,"opaque","premultiplied","unpremultiplied","inherit"],
  CullMode:[,"none","front","back"],
  ErrorFilter:[,"validation","out-of-memory","internal"],
  FeatureLevel:[,"compatibility","core"],
  FeatureName:{
  1:"core-features-and-limits",
  2:"depth-clip-control",
  3:"depth32float-stencil8",
  4:"texture-compression-bc",
  5:"texture-compression-bc-sliced-3d",
  6:"texture-compression-etc2",
  7:"texture-compression-astc",
  8:"texture-compression-astc-sliced-3d",
  9:"timestamp-query",
  10:"indirect-first-instance",
  11:"shader-f16",
  12:"rg11b10ufloat-renderable",
  13:"bgra8unorm-storage",
  14:"float32-filterable",
  15:"float32-blendable",
  16:"clip-distances",
  17:"dual-source-blending",
  18:"subgroups",
  19:"texture-formats-tier1",
  20:"texture-formats-tier2",
  21:"primitive-index",
  22:"texture-component-swizzle",
  23:"subgroup-size-control",
  327692:"chromium-experimental-unorm16-texture-formats",
  327729:"chromium-experimental-multi-draw-indirect",
  327732:"chromium-experimental-subgroup-matrix",
  },
  FilterMode:[,"nearest","linear"],
  FrontFace:[,"ccw","cw"],
  IndexFormat:[,"uint16","uint32"],
  InstanceFeatureName:[,"timed-wait-any","shader-source-spirv","multiple-devices-per-adapter"],
  LoadOp:[,"load","clear"],
  MipmapFilterMode:[,"nearest","linear"],
  OptionalBool:["false","true",],
  PowerPreference:[,"low-power","high-performance"],
  PredefinedColorSpace:[,"srgb","display-p3"],
  PrimitiveTopology:[,"point-list","line-list","line-strip","triangle-list","triangle-strip"],
  QueryType:[,"occlusion","timestamp"],
  SamplerBindingType:[,,"filtering","non-filtering","comparison"],
  Status:[,"success","error"],
  StencilOperation:[,"keep","zero","replace","invert","increment-clamp","decrement-clamp","increment-wrap","decrement-wrap"],
  StorageTextureAccess:[,,"write-only","read-only","read-write"],
  StoreOp:[,"store","discard"],
  SubgroupMatrixComponentType:[,"f32","f16","u32","i32","u8","i8"],
  SurfaceGetCurrentTextureStatus:[,"success-optimal","success-suboptimal","timeout","outdated","lost","error"],
  TextureAspect:[,"all","stencil-only","depth-only"],
  TextureDimension:[,"1d","2d","3d"],
  TextureFormat:[,"r8unorm","r8snorm","r8uint","r8sint","r16unorm","r16snorm","r16uint","r16sint","r16float","rg8unorm","rg8snorm","rg8uint","rg8sint","r32float","r32uint","r32sint","rg16unorm","rg16snorm","rg16uint","rg16sint","rg16float","rgba8unorm","rgba8unorm-srgb","rgba8snorm","rgba8uint","rgba8sint","bgra8unorm","bgra8unorm-srgb","rgb10a2uint","rgb10a2unorm","rg11b10ufloat","rgb9e5ufloat","rg32float","rg32uint","rg32sint","rgba16unorm","rgba16snorm","rgba16uint","rgba16sint","rgba16float","rgba32float","rgba32uint","rgba32sint","stencil8","depth16unorm","depth24plus","depth24plus-stencil8","depth32float","depth32float-stencil8","bc1-rgba-unorm","bc1-rgba-unorm-srgb","bc2-rgba-unorm","bc2-rgba-unorm-srgb","bc3-rgba-unorm","bc3-rgba-unorm-srgb","bc4-r-unorm","bc4-r-snorm","bc5-rg-unorm","bc5-rg-snorm","bc6h-rgb-ufloat","bc6h-rgb-float","bc7-rgba-unorm","bc7-rgba-unorm-srgb","etc2-rgb8unorm","etc2-rgb8unorm-srgb","etc2-rgb8a1unorm","etc2-rgb8a1unorm-srgb","etc2-rgba8unorm","etc2-rgba8unorm-srgb","eac-r11unorm","eac-r11snorm","eac-rg11unorm","eac-rg11snorm","astc-4x4-unorm","astc-4x4-unorm-srgb","astc-5x4-unorm","astc-5x4-unorm-srgb","astc-5x5-unorm","astc-5x5-unorm-srgb","astc-6x5-unorm","astc-6x5-unorm-srgb","astc-6x6-unorm","astc-6x6-unorm-srgb","astc-8x5-unorm","astc-8x5-unorm-srgb","astc-8x6-unorm","astc-8x6-unorm-srgb","astc-8x8-unorm","astc-8x8-unorm-srgb","astc-10x5-unorm","astc-10x5-unorm-srgb","astc-10x6-unorm","astc-10x6-unorm-srgb","astc-10x8-unorm","astc-10x8-unorm-srgb","astc-10x10-unorm","astc-10x10-unorm-srgb","astc-12x10-unorm","astc-12x10-unorm-srgb","astc-12x12-unorm","astc-12x12-unorm-srgb"],
  TextureSampleType:[,,"float","unfilterable-float","depth","sint","uint"],
  TextureViewDimension:[,"1d","2d","2d-array","cube","cube-array","3d"],
  ToneMappingMode:[,"standard","extended"],
  VertexFormat:[,"uint8","uint8x2","uint8x4","sint8","sint8x2","sint8x4","unorm8","unorm8x2","unorm8x4","snorm8","snorm8x2","snorm8x4","uint16","uint16x2","uint16x4","sint16","sint16x2","sint16x4","unorm16","unorm16x2","unorm16x4","snorm16","snorm16x2","snorm16x4","float16","float16x2","float16x4","float32","float32x2","float32x3","float32x4","uint32","uint32x2","uint32x3","uint32x4","sint32","sint32x2","sint32x3","sint32x4","unorm10-10-10-2","unorm8x4-bgra","snorm10-10-10-2"],
  VertexStepMode:[,"vertex","instance"],
  WGSLLanguageFeatureName:[,"readonly_and_readwrite_storage_textures","packed_4x8_integer_dot_product","unrestricted_pointer_parameters","pointer_composite_access","uniform_buffer_standard_layout","subgroup_id","texture_and_sampler_let","subgroup_uniformity","texture_formats_tier1","linear_indexing","immediate_address_space","buffer_view","swizzle_assignment","fragment_depth"],
  };
  
  var emwgpuStringToInt_DeviceLostReason = {
              'undefined': 1,  // For older browsers
              'unknown': 1,
              'destroyed': 2,
          };
  
  var handleException = (e) => {
      // Certain exception types we do not treat as errors since they are used for
      // internal control flow.
      // 1. ExitStatus, which is thrown by exit()
      // 2. "unwind", which is thrown by emscripten_unwind_to_js_event_loop() and others
      //    that wish to return to JS event loop.
      if (e instanceof ExitStatus || e == 'unwind') {
        return EXITSTATUS;
      }
      checkStackCookie();
      if (e instanceof WebAssembly.RuntimeError) {
        if (_emscripten_stack_get_current() <= 0) {
          err('Stack overflow detected.  You can try increasing -sSTACK_SIZE (currently set to 2097152)');
        }
      }
      quit_(1, e);
    };
  
  
  var keepRuntimeAlive = () => true;
  var _proc_exit = (code) => {
      EXITSTATUS = code;
      if (!keepRuntimeAlive()) {
        ABORT = true;
      }
      quit_(code, new ExitStatus(code));
    };
  
  
  var runtimeKeepaliveCounter = 0;
  /** @param {boolean|number=} implicit */
  var exitJS = (status, implicit) => {
      EXITSTATUS = status;
  
      checkUnflushedContent();
  
      // if exit() was called explicitly, warn the user if the runtime isn't actually being shut down
      if (keepRuntimeAlive() && !implicit) {
        var msg = `program exited (with status: ${status}), but keepRuntimeAlive() is set (counter=${runtimeKeepaliveCounter}) due to an async operation, so halting execution but not exiting the runtime or preventing further async execution (you can use emscripten_force_exit, if you want to force a true shutdown)`;
        err(msg);
      }
  
      _proc_exit(status);
    };
  var _exit = exitJS;
  
  
  var maybeExit = () => {
      if (!keepRuntimeAlive()) {
        try {
          _exit(EXITSTATUS);
        } catch (e) {
          handleException(e);
        }
      }
    };
  var callUserCallback = (func) => {
      if (ABORT) {
        err('user callback triggered after runtime exited or application aborted.  Ignoring.');
        return;
      }
      try {
        return func();
      } catch (e) {
        handleException(e);
      } finally {
        maybeExit();
      }
    };
  
  
  
  
  
  
  function _emwgpuAdapterRequestDevice(adapterPtr, futureId, deviceLostFutureId, devicePtr, queuePtr, descriptor) {
    adapterPtr = bigintToI53Checked(adapterPtr);
    futureId = bigintToI53Checked(futureId);
    deviceLostFutureId = bigintToI53Checked(deviceLostFutureId);
    devicePtr = bigintToI53Checked(devicePtr);
    queuePtr = bigintToI53Checked(queuePtr);
    descriptor = bigintToI53Checked(descriptor);
  
  
      var adapter = WebGPU.getJsObject(adapterPtr);
  
      var desc = {};
      if (descriptor) {
        assert(descriptor);assert(Number(HEAPU64[((descriptor)/8)]) === 0);
        var requiredFeatureCount = Number(HEAPU64[(((descriptor)+(24))/8)]);
        if (requiredFeatureCount) {
          var requiredFeaturesPtr = Number(HEAPU64[(((descriptor)+(32))/8)]);
          // requiredFeaturesPtr is a pointer to an array of FeatureName which is an enum of size uint32_t
          desc["requiredFeatures"] = Array.from(HEAPU32.subarray((((requiredFeaturesPtr)/4)), ((requiredFeaturesPtr + requiredFeatureCount * 4)/4)),
            (feature) => WebGPU.FeatureName[feature]);
        }
        var limitsPtr = Number(HEAPU64[(((descriptor)+(40))/8)]);
        if (limitsPtr) {
          assert(limitsPtr);
          var nextInChainPtr = Number(HEAPU64[((limitsPtr)/8)]);
          var requiredLimits = {};
          function setLimitU32IfDefined(name, basePtr, limitOffset, ignoreIfZero = false) {
            var ptr = basePtr + limitOffset;
            var value = HEAPU32[((ptr)/4)];
            if (value != 4294967295 && (!ignoreIfZero || value != 0)) {
              requiredLimits[name] = value;
            }
          }
          function setLimitU64IfDefined(name, basePtr, limitOffset) {
            var ptr = basePtr + limitOffset;
            // Handle WGPU_LIMIT_U64_UNDEFINED.
            var limitPart1 = HEAPU32[((ptr)/4)];
            var limitPart2 = HEAPU32[(((ptr)+(4))/4)];
            if (limitPart1 != 0xFFFFFFFF || limitPart2 != 0xFFFFFFFF) {
              requiredLimits[name] = readI53FromI64(ptr);
            }
          }
  
          setLimitU32IfDefined("maxTextureDimension1D",                     limitsPtr, 8);
          setLimitU32IfDefined("maxTextureDimension2D",                     limitsPtr, 12);
          setLimitU32IfDefined("maxTextureDimension3D",                     limitsPtr, 16);
          setLimitU32IfDefined("maxTextureArrayLayers",                     limitsPtr, 20);
          setLimitU32IfDefined("maxBindGroups",                             limitsPtr, 24);
          setLimitU32IfDefined('maxBindGroupsPlusVertexBuffers',            limitsPtr, 28);
          setLimitU32IfDefined('maxBindingsPerBindGroup',                   limitsPtr, 32);
          setLimitU32IfDefined("maxDynamicUniformBuffersPerPipelineLayout", limitsPtr, 36);
          setLimitU32IfDefined("maxDynamicStorageBuffersPerPipelineLayout", limitsPtr, 40);
          setLimitU32IfDefined("maxSampledTexturesPerShaderStage",          limitsPtr, 44);
          setLimitU32IfDefined("maxSamplersPerShaderStage",                 limitsPtr, 48);
          setLimitU32IfDefined("maxStorageBuffersPerShaderStage",           limitsPtr, 52);
          setLimitU32IfDefined("maxStorageTexturesPerShaderStage",          limitsPtr, 56);
          setLimitU32IfDefined("maxUniformBuffersPerShaderStage",           limitsPtr, 60);
          setLimitU32IfDefined("minUniformBufferOffsetAlignment",           limitsPtr, 80);
          setLimitU32IfDefined("minStorageBufferOffsetAlignment",           limitsPtr, 84);
          setLimitU64IfDefined("maxUniformBufferBindingSize",               limitsPtr, 64);
          setLimitU64IfDefined("maxStorageBufferBindingSize",               limitsPtr, 72);
          setLimitU32IfDefined("maxVertexBuffers",                          limitsPtr, 88);
          setLimitU64IfDefined("maxBufferSize",                             limitsPtr, 96);
          setLimitU32IfDefined("maxVertexAttributes",                       limitsPtr, 104);
          setLimitU32IfDefined("maxVertexBufferArrayStride",                limitsPtr, 108);
          setLimitU32IfDefined("maxInterStageShaderVariables",              limitsPtr, 112);
          setLimitU32IfDefined("maxColorAttachments",                       limitsPtr, 116);
          setLimitU32IfDefined("maxColorAttachmentBytesPerSample",          limitsPtr, 120);
          setLimitU32IfDefined("maxComputeWorkgroupStorageSize",            limitsPtr, 124);
          setLimitU32IfDefined("maxComputeInvocationsPerWorkgroup",         limitsPtr, 128);
          setLimitU32IfDefined("maxComputeWorkgroupSizeX",                  limitsPtr, 132);
          setLimitU32IfDefined("maxComputeWorkgroupSizeY",                  limitsPtr, 136);
          setLimitU32IfDefined("maxComputeWorkgroupSizeZ",                  limitsPtr, 140);
          setLimitU32IfDefined("maxComputeWorkgroupsPerDimension",          limitsPtr, 144);
          // Not present in all browsers. If the app requested 0, avoid passing it through so it won't cause an error.
          setLimitU32IfDefined("maxImmediateSize",                          limitsPtr, 148, true);
  
          if (nextInChainPtr !== 0) {
            var sType = HEAP32[(((nextInChainPtr)+(8))/4)];
            assert(sType === 15);
            assert(0 === Number(HEAPU64[((nextInChainPtr)/8)]));
            var compatibilityModeLimitsPtr = nextInChainPtr;
            assert(compatibilityModeLimitsPtr);assert(Number(HEAPU64[((compatibilityModeLimitsPtr)/8)]) === 0);
            // If not present in the browser, don't request these, otherwise they'll cause an error.
            // (Technically, if any of these is higher than the PerShaderStage equivalent, we should
            // raise the PerShaderStage limit instead, but that's complex and apps should be able to
            // deal with that themselves.)
            if ('maxStorageBuffersInVertexStage' in GPUSupportedLimits.prototype) {
              setLimitU32IfDefined('maxStorageBuffersInVertexStage',    compatibilityModeLimitsPtr, 16);
              setLimitU32IfDefined('maxStorageTexturesInVertexStage',   compatibilityModeLimitsPtr, 20);
              setLimitU32IfDefined('maxStorageBuffersInFragmentStage',  compatibilityModeLimitsPtr, 24);
              setLimitU32IfDefined('maxStorageTexturesInFragmentStage', compatibilityModeLimitsPtr, 28);
            }
          }
  
          desc["requiredLimits"] = requiredLimits;
        }
  
        var defaultQueuePtr = Number(HEAPU64[(((descriptor)+(48))/8)]);
        if (defaultQueuePtr) {
          var defaultQueueDesc = {
            "label": WebGPU.makeStringFromOptionalStringView(
              defaultQueuePtr + 8),
          };
          desc["defaultQueue"] = defaultQueueDesc;
        }
        desc["label"] = WebGPU.makeStringFromOptionalStringView(
          descriptor + 8
        );
      }
  
       // requestDevice
      WebGPU.Internals.futureInsert(futureId, adapter.requestDevice(desc).then((device) => {
         // requestDevice fulfilled
        callUserCallback(() => {
          WebGPU.Internals.jsObjectInsert(queuePtr, device.queue);
          WebGPU.Internals.jsObjectInsert(devicePtr, device);
  
          devicePtr = BigInt(devicePtr);
  
          // Set up device lost promise resolution.
          assert(deviceLostFutureId);
          // Don't keepalive here, because this isn't guaranteed to ever happen.
          WebGPU.Internals.futureInsert(deviceLostFutureId, device.lost.then((info) => {
            // If the runtime has exited, avoid calling callUserCallback as it
            // will print an error (e.g. if the device got freed during shutdown).
            callUserCallback(() => {
              // Unset the uncaptured error handler.
              device.onuncapturederror = (ev) => {};
              var sp = stackSave();
              var messagePtr = stringToUTF8OnStack(info.message);
              _emwgpuOnDeviceLostCompleted(deviceLostFutureId, emwgpuStringToInt_DeviceLostReason[info.reason],
                BigInt(messagePtr));
              stackRestore(sp);
            });
          }));
  
          // Set up uncaptured error handlers.
          assert(typeof GPUValidationError != 'undefined');
          assert(typeof GPUOutOfMemoryError != 'undefined');
          assert(typeof GPUInternalError != 'undefined');
          device.onuncapturederror = (ev) => {
              var type = 5;
              if (ev.error instanceof GPUValidationError) type = 2;
              else if (ev.error instanceof GPUOutOfMemoryError) type = 3;
              else if (ev.error instanceof GPUInternalError) type = 4;
              var sp = stackSave();
              var messagePtr = stringToUTF8OnStack(ev.error.message);
              _emwgpuOnUncapturedError(BigInt(devicePtr), type, BigInt(messagePtr));
              stackRestore(sp);
          };
  
          _emwgpuOnRequestDeviceCompleted(futureId, 1,
            BigInt(devicePtr), 0n);
        });
      }, (ex) => {
         // requestDevice rejected
        callUserCallback(() => {
          var sp = stackSave();
          var messagePtr = stringToUTF8OnStack(ex.message);
          _emwgpuOnRequestDeviceCompleted(futureId, 3,
            BigInt(devicePtr), BigInt(messagePtr));
          if (deviceLostFutureId) {
            _emwgpuOnDeviceLostCompleted(deviceLostFutureId, 4,
              BigInt(messagePtr));
          }
          stackRestore(sp);
        });
      }));
    ;
  }

  
  
  function _emwgpuBufferDestroy(bufferPtr) {
    bufferPtr = bigintToI53Checked(bufferPtr);
  
  
      var buffer = WebGPU.getJsObject(bufferPtr);
      var onUnmap = WebGPU.Internals.bufferOnUnmaps[bufferPtr];
      if (onUnmap) {
        for (var i = 0; i < onUnmap.length; ++i) {
          onUnmap[i]();
        }
        delete WebGPU.Internals.bufferOnUnmaps[bufferPtr];
      }
  
      buffer.destroy();
    ;
  }

  
  
  
  
  
  
  var _emwgpuBufferGetConstMappedRange = function(bufferPtr, offset, size) {
    bufferPtr = bigintToI53Checked(bufferPtr);
    offset = bigintToI53Checked(offset);
    size = bigintToI53Checked(size);
  
  var ret = (() => { 
      var buffer = WebGPU.getJsObject(bufferPtr);
  
      if (size === 0) warnOnce('getMappedRange size=0 no longer means WGPU_WHOLE_MAP_SIZE');
  
      if (size == -1) size = undefined;
  
      var mapped;
      try {
        mapped = buffer.getMappedRange(offset, size);
      } catch (ex) {
        err(`buffer.getMappedRange(${offset}, ${size}) failed: ${ex}`);
        return 0n;
      }
      var data = _memalign(16, mapped.byteLength);
      HEAPU8.set(new Uint8Array(mapped), data);
      WebGPU.Internals.bufferOnUnmaps[bufferPtr].push(() => _free(data));
      return data;
     })();
  return BigInt(ret);
  };

  
  
  
  
  var _emwgpuBufferMapAsync = function(bufferPtr, futureId, mode, offset, size) {
    bufferPtr = bigintToI53Checked(bufferPtr);
    futureId = bigintToI53Checked(futureId);
    mode = bigintToI53Checked(mode);
    offset = bigintToI53Checked(offset);
    size = bigintToI53Checked(size);
  
  
      var buffer = WebGPU.getJsObject(bufferPtr);
      WebGPU.Internals.bufferOnUnmaps[bufferPtr] = [];
  
      if (size == -1) size = undefined;
  
       // mapAsync
      WebGPU.Internals.futureInsert(futureId, buffer.mapAsync(mode, offset, size).then(() => {
         // mapAsync fulfilled
        callUserCallback(() => {
          _emwgpuOnMapAsyncCompleted(futureId, 1,
            0n);
        });
      }, (ex) => {
         // mapAsync rejected
        callUserCallback(() => {
          var sp = stackSave();
          var messagePtr = stringToUTF8OnStack(ex.message);
          var status =
            ex.name === 'AbortError' ? 4 :
            ex.name === 'OperationError' ? 3 :
            0;
          assert(status);
          _emwgpuOnMapAsyncCompleted(futureId, status, BigInt(messagePtr));
          delete WebGPU.Internals.bufferOnUnmaps[bufferPtr];
        });
      }));
    ;
  };

  
  
  function _emwgpuBufferUnmap(bufferPtr) {
    bufferPtr = bigintToI53Checked(bufferPtr);
  
  
      var buffer = WebGPU.getJsObject(bufferPtr);
  
      var onUnmap = WebGPU.Internals.bufferOnUnmaps[bufferPtr];
      if (!onUnmap) {
        // Already unmapped
        return;
      }
  
      for (var i = 0; i < onUnmap.length; ++i) {
        onUnmap[i]();
      }
      delete WebGPU.Internals.bufferOnUnmaps[bufferPtr]
  
      buffer.unmap();
    ;
  }

  
  
  function _emwgpuDelete(ptr) {
    ptr = bigintToI53Checked(ptr);
  
  
      delete WebGPU.Internals.jsObjects[ptr];
    ;
  }

  
  
  
  
  function _emwgpuDeviceCreateBuffer(devicePtr, descriptor, bufferPtr) {
    devicePtr = bigintToI53Checked(devicePtr);
    descriptor = bigintToI53Checked(descriptor);
    bufferPtr = bigintToI53Checked(bufferPtr);
  
  
      assert(descriptor);assert(Number(HEAPU64[((descriptor)/8)]) === 0);
  
      var mappedAtCreation = !!(HEAPU32[(((descriptor)+(40))/4)]);
  
      var desc = {
        "label": WebGPU.makeStringFromOptionalStringView(
          descriptor + 8),
        "usage": HEAPU32[(((descriptor)+(24))/4)],
        "size": readI53FromI64((descriptor)+(32)),
        "mappedAtCreation": mappedAtCreation,
      };
  
      var device = WebGPU.getJsObject(devicePtr);
      var buffer;
      try {
        buffer = device.createBuffer(desc);
      } catch (ex) {
        // The only exception should be RangeError if mapping at creation ran out of memory.
        assert(ex instanceof RangeError);
        assert(mappedAtCreation);
        err('createBuffer threw:', ex);
        return false;
      }
      WebGPU.Internals.jsObjectInsert(bufferPtr, buffer);
      if (mappedAtCreation) {
        WebGPU.Internals.bufferOnUnmaps[bufferPtr] = [];
      }
      return true;
    ;
  }

  
  
  
  
  function _emwgpuDeviceCreateShaderModule(devicePtr, descriptor, shaderModulePtr) {
    devicePtr = bigintToI53Checked(devicePtr);
    descriptor = bigintToI53Checked(descriptor);
    shaderModulePtr = bigintToI53Checked(shaderModulePtr);
  
  
      assert(descriptor);
      var nextInChainPtr = Number(HEAPU64[((descriptor)/8)]);
      assert(nextInChainPtr !== 0);
      var sType = HEAP32[(((nextInChainPtr)+(8))/4)];
  
      var desc = {
        "label": WebGPU.makeStringFromOptionalStringView(
          descriptor + 8),
        "code": "",
      };
  
      switch (sType) {
        case 2: {
          desc["code"] = WebGPU.makeStringFromStringView(
            nextInChainPtr + 16
          );
          break;
        }
        default: abort('unrecognized ShaderModule sType');
      }
  
      var device = WebGPU.getJsObject(devicePtr);
      WebGPU.Internals.jsObjectInsert(shaderModulePtr, device.createShaderModule(desc));
    ;
  }

  
  var _emwgpuDeviceDestroy = (devicePtr) => {
      const device = WebGPU.getJsObject(devicePtr);
      // Remove the onuncapturederror handler which holds a pointer to the WGPUDevice.
      device.onuncapturederror = null;
      device.destroy()
    };

  
  
  
  
  
  
  
  function _emwgpuInstanceRequestAdapter(instancePtr, futureId, options, adapterPtr) {
    instancePtr = bigintToI53Checked(instancePtr);
    futureId = bigintToI53Checked(futureId);
    options = bigintToI53Checked(options);
    adapterPtr = bigintToI53Checked(adapterPtr);
  
  
      var opts;
      if (options) {
        assert(options);
        opts = {
          "featureLevel": WebGPU.FeatureLevel[HEAP32[(((options)+(8))/4)]],
          "powerPreference": WebGPU.PowerPreference[HEAP32[(((options)+(12))/4)]],
          "forceFallbackAdapter":
            !!(HEAPU32[(((options)+(16))/4)]),
        };
  
        var nextInChainPtr = Number(HEAPU64[((options)/8)]);
        if (nextInChainPtr !== 0) {
          var sType = HEAP32[(((nextInChainPtr)+(8))/4)];
          assert(sType === 11);
          assert(0 === Number(HEAPU64[((nextInChainPtr)/8)]));
          var webxrOptions = nextInChainPtr;
          assert(webxrOptions);assert(Number(HEAPU64[((webxrOptions)/8)]) === 0);
          opts.xrCompatible = !!(HEAPU32[(((webxrOptions)+(16))/4)]);
        }
      }
  
      if (!('gpu' in navigator)) {
        var sp = stackSave();
        var messagePtr = stringToUTF8OnStack('WebGPU not available on this browser (navigator.gpu is not available)');
        _emwgpuOnRequestAdapterCompleted(futureId, 3,
          BigInt(adapterPtr), BigInt(messagePtr));
        stackRestore(sp);
        return;
      }
  
       // requestAdapter
      WebGPU.Internals.futureInsert(futureId, navigator.gpu.requestAdapter(opts).then((adapter) => {
         // requestAdapter fulfilled
        callUserCallback(() => {
          if (adapter) {
            WebGPU.Internals.jsObjectInsert(adapterPtr, adapter);
            _emwgpuOnRequestAdapterCompleted(futureId, 1,
              BigInt(adapterPtr), 0n);
          } else {
            var sp = stackSave();
            var messagePtr = stringToUTF8OnStack('WebGPU not available on this browser (requestAdapter returned null)');
            _emwgpuOnRequestAdapterCompleted(futureId, 3,
              BigInt(adapterPtr), BigInt(messagePtr));
            stackRestore(sp);
          }
        });
      }, (ex) => {
         // requestAdapter rejected
        callUserCallback(() => {
          var sp = stackSave();
          var messagePtr = stringToUTF8OnStack(ex.message);
          _emwgpuOnRequestAdapterCompleted(futureId, 4,
            BigInt(adapterPtr), BigInt(messagePtr));
          stackRestore(sp);
        });
      }));
    ;
  }

  
  
  
  
  var _emwgpuQueueOnSubmittedWorkDone = function(queuePtr, futureId) {
    queuePtr = bigintToI53Checked(queuePtr);
    futureId = bigintToI53Checked(futureId);
  
  
      var queue = WebGPU.getJsObject(queuePtr);
  
       // onSubmittedWorkDone
      WebGPU.Internals.futureInsert(futureId, queue.onSubmittedWorkDone().then(() => {
         // onSubmittedWorkDone fulfilled (assumed not to reject)
        callUserCallback(() => {
          _emwgpuOnWorkDoneCompleted(futureId, 1);
        });
      }));
    ;
  };

  
  
  
  var _emwgpuWaitAny = function(futurePtr, futureCount, timeoutMSPtr) {
    futurePtr = bigintToI53Checked(futurePtr);
    futureCount = bigintToI53Checked(futureCount);
    timeoutMSPtr = bigintToI53Checked(timeoutMSPtr);
  
  return Asyncify.handleAsync(async () => {
      var promises = [];
      if (timeoutMSPtr) {
        var timeoutMS = HEAP32[((timeoutMSPtr)/4)];
        promises.length = futureCount + 1;
        promises[futureCount] = new Promise((resolve) => setTimeout(resolve, timeoutMS, 0));
      } else {
        promises.length = futureCount;
      }
  
      for (var i = 0; i < futureCount; ++i) {
        // If any FutureID is not tracked, it means it must be done.
        var futureId = readI53FromI64((futurePtr + i * 8));
        if (!(futureId in WebGPU.Internals.futures)) {
          return futureId;
        }
        promises[i] = WebGPU.Internals.futures[futureId];
      }
  
      return await Promise.race(promises);
    });
  };
  _emwgpuWaitAny.isAsync = true;

  var ENV = {
  };
  
  var getExecutableName = () => thisProgram;
  var getEnvStrings = () => {
      if (!getEnvStrings.strings) {
        // Default values.
        var lang = (globalThis.navigator?.language ?? 'C').replace('-', '_') + '.UTF-8';
        var env = {
          'USER': 'web_user',
          'LOGNAME': 'web_user',
          'PATH': '/',
          'PWD': '/',
          'HOME': '/home/web_user',
          'LANG': lang,
          '_': getExecutableName()
        };
        // Apply the user-provided values, if any.
        for (var x in ENV) {
          // x is a key in ENV; if ENV[x] is undefined, that means it was
          // explicitly set to be so. We allow user code to do that to
          // force variables with default values to remain unset.
          if (ENV[x] === undefined) delete env[x];
          else env[x] = ENV[x];
        }
        var strings = [];
        for (var x in env) {
          strings.push(`${x}=${env[x]}`);
        }
        getEnvStrings.strings = strings;
      }
      return getEnvStrings.strings;
    };
  
  
  
  function _environ_get(__environ, environ_buf) {
    __environ = bigintToI53Checked(__environ);
    environ_buf = bigintToI53Checked(environ_buf);
  
  
      var bufSize = 0;
      var envp = 0;
      for (var string of getEnvStrings()) {
        var ptr = environ_buf + bufSize;
        HEAPU64[(((__environ)+(envp))/8)] = BigInt(ptr);
        bufSize += stringToUTF8(string, ptr, Infinity) + 1;
        envp += 8;
      }
      return 0;
    ;
  }

  
  
  
  function _environ_sizes_get(penviron_count, penviron_buf_size) {
    penviron_count = bigintToI53Checked(penviron_count);
    penviron_buf_size = bigintToI53Checked(penviron_buf_size);
  
  
      var strings = getEnvStrings();
      HEAPU64[((penviron_count)/8)] = BigInt(strings.length);
      var bufSize = 0;
      for (var string of strings) {
        bufSize += lengthBytesUTF8(string) + 1;
      }
      HEAPU64[((penviron_buf_size)/8)] = BigInt(bufSize);
      return 0;
    ;
  }


  function _fd_close(fd) {
  try {
  
      var stream = SYSCALLS.getStreamFromFD(fd);
      FS.close(stream);
      return 0;
    } catch (e) {
    if (typeof FS == 'undefined' || !(e.name === 'ErrnoError')) throw e;
    return e.errno;
  }
  }
  

  
  /** @param {number=} offset */
  var doReadv = (stream, iov, iovcnt, offset) => {
      var ret = 0;
      for (var i = 0; i < iovcnt; i++) {
        var ptr = Number(HEAPU64[((iov)/8)]);
        var len = Number(HEAPU64[(((iov)+(8))/8)]);
        iov += 16;
        try {
          var curr = FS.read(stream, HEAP8, ptr, len, offset);
        } catch (e) {
          // On a non-blocking stream a subsequent read may would-block after we
          // already gathered data. POSIX readv is a single gather-read: return
          // what we have rather than failing the whole call.
          if (ret > 0 && e instanceof FS.ErrnoError &&
              (e.errno == 6 || e.errno == 6)) {
            break;
          }
          throw e;
        }
        if (curr < 0) return -1;
        ret += curr;
        if (curr < len) break; // nothing more to read
        if (typeof offset != 'undefined') {
          offset += curr;
        }
      }
      return ret;
    };
  
  
  
  function _fd_read(fd, iov, iovcnt, pnum) {
    iov = bigintToI53Checked(iov);
    iovcnt = bigintToI53Checked(iovcnt);
    pnum = bigintToI53Checked(pnum);
  
  
  try {
  
      var stream = SYSCALLS.getStreamFromFD(fd);
      var num = doReadv(stream, iov, iovcnt);
      HEAPU64[((pnum)/8)] = BigInt(num);
      return 0;
    } catch (e) {
    if (typeof FS == 'undefined' || !(e.name === 'ErrnoError')) throw e;
    return e.errno;
  }
  ;
  }

  
  
  function _fd_seek(fd, offset, whence, newOffset) {
    offset = bigintToI53Checked(offset);
    newOffset = bigintToI53Checked(newOffset);
  
  
  try {
  
      if (isNaN(offset)) return 22;
      var stream = SYSCALLS.getStreamFromFD(fd);
      FS.llseek(stream, offset, whence);
      HEAP64[((newOffset)/8)] = BigInt(stream.position);
      if (stream.getdents && !offset && whence === 0) stream.getdents = null; // reset readdir state
      return 0;
    } catch (e) {
    if (typeof FS == 'undefined' || !(e.name === 'ErrnoError')) throw e;
    return e.errno;
  }
  ;
  }

  
  
  /** @param {number=} offset */
  var doWritev = (stream, iov, iovcnt, offset) => {
      // Gather all iovecs into one contiguous buffer and issue a single
      // FS.write, matching POSIX writev's single gather-write semantics (as
      // __syscall_sendmsg already does). Per-iovec writes fragment a stream
      // socket send into multiple segments, breaking stream byte semantics.
      if (iovcnt == 1) {
        // Single iovec: write directly from HEAP8, no gather buffer needed.
        return FS.write(stream, HEAP8, Number(HEAPU64[((iov)/8)]), Number(HEAPU64[(((iov)+(8))/8)]), offset);
      }
      var total = 0;
      for (var i = 0, p = iov; i < iovcnt; i++, p += 16) {
        total += Number(HEAPU64[(((p)+(8))/8)]);
      }
      var view = new Uint8Array(total);
      var voff = 0;
      for (var i = 0; i < iovcnt; i++, iov += 16) {
        var ptr = Number(HEAPU64[((iov)/8)]);
        var len = Number(HEAPU64[(((iov)+(8))/8)]);
        view.set(HEAPU8.subarray(ptr, ptr + len), voff);
        voff += len;
      }
      return FS.write(stream, view, 0, total, offset);
    };
  
  
  
  function _fd_write(fd, iov, iovcnt, pnum) {
    iov = bigintToI53Checked(iov);
    iovcnt = bigintToI53Checked(iovcnt);
    pnum = bigintToI53Checked(pnum);
  
  
  try {
  
      var stream = SYSCALLS.getStreamFromFD(fd);
      var num = doWritev(stream, iov, iovcnt);
      HEAPU64[((pnum)/8)] = BigInt(num);
      return 0;
    } catch (e) {
    if (typeof FS == 'undefined' || !(e.name === 'ErrnoError')) throw e;
    return e.errno;
  }
  ;
  }

  
  
  function _wgpuAdapterGetInfo(adapterPtr, info) {
    adapterPtr = bigintToI53Checked(adapterPtr);
    info = bigintToI53Checked(info);
  
  
      var adapter = WebGPU.getJsObject(adapterPtr);
      WebGPU.fillAdapterInfoStruct(adapter.info, info);
      return 1;
    ;
  }

  
  
  function _wgpuAdapterGetLimits(adapterPtr, limitsOutPtr) {
    adapterPtr = bigintToI53Checked(adapterPtr);
    limitsOutPtr = bigintToI53Checked(limitsOutPtr);
  
  
      var adapter = WebGPU.getJsObject(adapterPtr);
      WebGPU.fillLimitStruct(adapter.limits, limitsOutPtr);
      return 1;
    ;
  }

  
  
  function _wgpuAdapterHasFeature(adapterPtr, featureEnumValue) {
    adapterPtr = bigintToI53Checked(adapterPtr);
  
  
      var adapter = WebGPU.getJsObject(adapterPtr);
      return adapter.features.has(WebGPU.FeatureName[featureEnumValue]);
    ;
  }

  
  
  var _wgpuBufferGetSize = function(bufferPtr) {
    bufferPtr = bigintToI53Checked(bufferPtr);
  
  var ret = (() => { 
      var buffer = WebGPU.getJsObject(bufferPtr);
      // 64-bit
      return buffer.size;
     })();
  return BigInt(ret);
  };

  
  
  
  
  var _wgpuCommandEncoderBeginComputePass = function(encoderPtr, descriptor) {
    encoderPtr = bigintToI53Checked(encoderPtr);
    descriptor = bigintToI53Checked(descriptor);
  
  var ret = (() => { 
      var desc;
  
      if (descriptor) {
        assert(descriptor);assert(Number(HEAPU64[((descriptor)/8)]) === 0);
        desc = {
          "label": WebGPU.makeStringFromOptionalStringView(
            descriptor + 8),
          "timestampWrites": WebGPU.makePassTimestampWrites(
            Number(HEAPU64[(((descriptor)+(24))/8)])),
        };
      }
      var commandEncoder = WebGPU.getJsObject(encoderPtr);
      var ptr = _emwgpuCreateComputePassEncoder(0n);
      WebGPU.Internals.jsObjectInsert(ptr, commandEncoder.beginComputePass(desc));
      return ptr;
     })();
  return BigInt(ret);
  };

  
  
  function _wgpuCommandEncoderCopyBufferToBuffer(encoderPtr, srcPtr, srcOffset, dstPtr, dstOffset, size) {
    encoderPtr = bigintToI53Checked(encoderPtr);
    srcPtr = bigintToI53Checked(srcPtr);
    srcOffset = bigintToI53Checked(srcOffset);
    dstPtr = bigintToI53Checked(dstPtr);
    dstOffset = bigintToI53Checked(dstOffset);
    size = bigintToI53Checked(size);
  
  
      var commandEncoder = WebGPU.getJsObject(encoderPtr);
      var src = WebGPU.getJsObject(srcPtr);
      var dst = WebGPU.getJsObject(dstPtr);
      commandEncoder.copyBufferToBuffer(src, srcOffset, dst, dstOffset, size);
    ;
  }

  
  
  
  var _wgpuCommandEncoderFinish = function(encoderPtr, descriptor) {
    encoderPtr = bigintToI53Checked(encoderPtr);
    descriptor = bigintToI53Checked(descriptor);
  
  var ret = (() => { 
      // TODO: Use the descriptor.
      var commandEncoder = WebGPU.getJsObject(encoderPtr);
      var ptr = _emwgpuCreateCommandBuffer(0n);
      WebGPU.Internals.jsObjectInsert(ptr, commandEncoder.finish());
      return ptr;
     })();
  return BigInt(ret);
  };

  
  
  function _wgpuComputePassEncoderDispatchWorkgroups(passPtr, x, y, z) {
    passPtr = bigintToI53Checked(passPtr);
  
  
      assert(x >= 0);
      assert(y >= 0);
      assert(z >= 0);
      var pass = WebGPU.getJsObject(passPtr);
      pass.dispatchWorkgroups(x, y, z);
    ;
  }

  
  
  function _wgpuComputePassEncoderEnd(passPtr) {
    passPtr = bigintToI53Checked(passPtr);
  
  
      var pass = WebGPU.getJsObject(passPtr);
      pass.end();
    ;
  }

  
  
  
  function _wgpuComputePassEncoderSetBindGroup(passPtr, groupIndex, groupPtr, dynamicOffsetCount, dynamicOffsetsPtr) {
    passPtr = bigintToI53Checked(passPtr);
    groupPtr = bigintToI53Checked(groupPtr);
    dynamicOffsetCount = bigintToI53Checked(dynamicOffsetCount);
    dynamicOffsetsPtr = bigintToI53Checked(dynamicOffsetsPtr);
  
  
      assert(groupIndex >= 0);
      var pass = WebGPU.getJsObject(passPtr);
      var group = WebGPU.getJsObject(groupPtr);
      if (dynamicOffsetCount == 0) {
        pass.setBindGroup(groupIndex, group);
      } else {
        pass.setBindGroup(groupIndex, group, HEAPU32, ((dynamicOffsetsPtr)/4), dynamicOffsetCount);
      }
    ;
  }

  
  
  function _wgpuComputePassEncoderSetPipeline(passPtr, pipelinePtr) {
    passPtr = bigintToI53Checked(passPtr);
    pipelinePtr = bigintToI53Checked(pipelinePtr);
  
  
      var pass = WebGPU.getJsObject(passPtr);
      var pipeline = WebGPU.getJsObject(pipelinePtr);
      pass.setPipeline(pipeline);
    ;
  }

  
  
  
  var _wgpuComputePipelineGetBindGroupLayout = function(pipelinePtr, groupIndex) {
    pipelinePtr = bigintToI53Checked(pipelinePtr);
  
  var ret = (() => { 
      assert(groupIndex >= 0);
      var pipeline = WebGPU.getJsObject(pipelinePtr);
      var ptr = _emwgpuCreateBindGroupLayout(0n);
      WebGPU.Internals.jsObjectInsert(ptr, pipeline.getBindGroupLayout(groupIndex));
      return ptr;
     })();
  return BigInt(ret);
  };

  
  
  
  
  
  var _wgpuDeviceCreateBindGroup = function(devicePtr, descriptor) {
    devicePtr = bigintToI53Checked(devicePtr);
    descriptor = bigintToI53Checked(descriptor);
  
  var ret = (() => { 
      assert(descriptor);assert(Number(HEAPU64[((descriptor)/8)]) === 0);
  
      function makeEntry(entryPtr) {
        assert(entryPtr);
  
        var bufferPtr = Number(HEAPU64[(((entryPtr)+(16))/8)]);
        var samplerPtr = Number(HEAPU64[(((entryPtr)+(40))/8)]);
        var textureViewPtr = Number(HEAPU64[(((entryPtr)+(48))/8)]);
        var externalTexturePtr = 0;
        WebGPU.iterateExtensions(entryPtr, {
          14: (ptr) => {
            externalTexturePtr = Number(HEAPU64[(((ptr)+(16))/8)]);
          },
        });
        assert((bufferPtr !== 0) + (samplerPtr !== 0) + (textureViewPtr !== 0) + (externalTexturePtr !== 0) === 1);
  
        var resource;
        if (bufferPtr) {
          // Note the sentinel UINT64_MAX will be read as -1.
          var size = readI53FromI64((entryPtr)+(32));
          if (size == -1) size = undefined;
  
          resource = {
            "buffer": WebGPU.getJsObject(bufferPtr),
            "offset": readI53FromI64((entryPtr)+(24)),
            "size": size,
          };
        } else {
          resource = WebGPU.getJsObject(samplerPtr || textureViewPtr || externalTexturePtr);
        }
        return {
          "binding": HEAPU32[(((entryPtr)+(8))/4)],
          "resource": resource,
        };
      }
  
      function makeEntries(count, entriesPtrs) {
        var entries = [];
        for (var i = 0; i < count; ++i) {
          entries.push(makeEntry(entriesPtrs +
              56 * i));
        }
        return entries;
      }
  
      var desc = {
        "label": WebGPU.makeStringFromOptionalStringView(
          descriptor + 8),
        "layout": WebGPU.getJsObject(
          Number(HEAPU64[(((descriptor)+(24))/8)])),
        "entries": makeEntries(
          Number(HEAPU64[(((descriptor)+(32))/8)]),
          Number(HEAPU64[(((descriptor)+(40))/8)])
        ),
      };
  
      var device = WebGPU.getJsObject(devicePtr);
      var ptr = _emwgpuCreateBindGroup(0n);
      WebGPU.Internals.jsObjectInsert(ptr, device.createBindGroup(desc));
      return ptr;
     })();
  return BigInt(ret);
  };

  
  
  
  
  var _wgpuDeviceCreateCommandEncoder = function(devicePtr, descriptor) {
    devicePtr = bigintToI53Checked(devicePtr);
    descriptor = bigintToI53Checked(descriptor);
  
  var ret = (() => { 
      var desc;
      if (descriptor) {
        assert(descriptor);assert(Number(HEAPU64[((descriptor)/8)]) === 0);
        desc = {
          "label": WebGPU.makeStringFromOptionalStringView(
            descriptor + 8),
        };
      }
      var device = WebGPU.getJsObject(devicePtr);
      var ptr = _emwgpuCreateCommandEncoder(0n);
      WebGPU.Internals.jsObjectInsert(ptr, device.createCommandEncoder(desc));
      return ptr;
     })();
  return BigInt(ret);
  };

  
  
  
  var _wgpuDeviceCreateComputePipeline = function(devicePtr, descriptor) {
    devicePtr = bigintToI53Checked(devicePtr);
    descriptor = bigintToI53Checked(descriptor);
  
  var ret = (() => { 
      var desc = WebGPU.makeComputePipelineDesc(descriptor);
      var device = WebGPU.getJsObject(devicePtr);
      var ptr = _emwgpuCreateComputePipeline(0n);
      WebGPU.Internals.jsObjectInsert(ptr, device.createComputePipeline(desc));
      return ptr;
     })();
  return BigInt(ret);
  };

  
  
  function _wgpuInstanceHasWGSLLanguageFeature(instance, featureEnumValue) {
    instance = bigintToI53Checked(instance);
  
  
      if (!('wgslLanguageFeatures' in navigator.gpu)) {
        return false;
      }
      return navigator.gpu.wgslLanguageFeatures.has(WebGPU.WGSLLanguageFeatureName[featureEnumValue]);
    ;
  }

  
  
  
  var _wgpuQueueSubmit = function(queuePtr, commandCount, commands) {
    queuePtr = bigintToI53Checked(queuePtr);
    commandCount = bigintToI53Checked(commandCount);
    commands = bigintToI53Checked(commands);
  
  
      assert(commands % 4 === 0);
      var queue = WebGPU.getJsObject(queuePtr);
      var cmds = Array.from(HEAP64.subarray((((commands)/8)), ((commands + commandCount * 8)/8)),
        (id) => WebGPU.getJsObject(id));
      queue.submit(cmds);
    ;
  };

  
  
  
  function _wgpuQueueWriteBuffer(queuePtr, bufferPtr, bufferOffset, data, size) {
    queuePtr = bigintToI53Checked(queuePtr);
    bufferPtr = bigintToI53Checked(bufferPtr);
    bufferOffset = bigintToI53Checked(bufferOffset);
    data = bigintToI53Checked(data);
    size = bigintToI53Checked(size);
  
  
      var queue = WebGPU.getJsObject(queuePtr);
      var buffer = WebGPU.getJsObject(bufferPtr);
      // There is a size limitation for ArrayBufferView. Work around by passing in a subarray
      // instead of the whole heap. crbug.com/1201109
      var subarray = HEAPU8.subarray(data, data + size);
      queue.writeBuffer(buffer, bufferOffset, subarray, 0, size);
    ;
  }


  var runAndAbortIfError = (func) => {
      try {
        return func();
      } catch (e) {
        abort(e);
      }
    };
  
  
  var createNamedFunction = (name, func) => Object.defineProperty(func, 'name', { value: name });
  
  var runtimeKeepalivePush = () => {
      runtimeKeepaliveCounter += 1;
    };
  
  var runtimeKeepalivePop = () => {
      assert(runtimeKeepaliveCounter > 0);
      runtimeKeepaliveCounter -= 1;
    };
  var Asyncify = {
  instrumentWasmImports(imports) {
        assert('Suspending' in WebAssembly, 'JSPI not supported by current environment. Perhaps it needs to be enabled via flags?');
        var importPattern = /^(invoke_.*|__asyncjs__.*)$/;
  
        for (let [x, original] of Object.entries(imports)) {
          if (typeof original == 'function') {
            let isAsyncifyImport = original.isAsync || importPattern.test(x);
            // Wrap async imports with a suspending WebAssembly function.
            if (isAsyncifyImport) {
              imports[x] = original = new WebAssembly.Suspending(original);
            }
          }
        }
      },
  instrumentWasmExports(exports) {
        var exportPattern = /^(bicore_adetail_image|bicore_ggml_backend_graph_copy|bicore_ggml_backend_graph_copy_free|bicore_ggml_bf16_to_fp32|bicore_ggml_fp32_to_bf16|bicore_ggml_graph_plan|bicore_ggml_init|bicore_ggml_tallocr_new|bicore_ggml_threadpool_params_default|bicore_gguf_init_from_buffer|bicore_gguf_init_from_callback|bicore_gguf_init_from_file|bicore_preprocess_canny|bicore_sd_get_preview_info|bicore_upscale|convert|convert_with_components|disable_imatrix_collection|enable_imatrix_collection|free_adetailer_ctx|free_sd_audio|free_sd_ctx|free_sd_image_generation_result|free_sd_images|free_sd_video_generation_result|free_upscaler_ctx|free_video_upscaler_ctx|generate_image|generate_video|get_upscale_factor|get_upscaler_model_scale|ggml_abs|ggml_abs_inplace|ggml_acc|ggml_acc_inplace|ggml_add|ggml_add_cast|ggml_add_id|ggml_add_inplace|ggml_add_rel_pos|ggml_add_rel_pos_inplace|ggml_arange|ggml_are_same_shape|ggml_are_same_stride|ggml_argmax|ggml_argsort|ggml_argsort_top_k|ggml_backend_alloc_buffer|ggml_backend_alloc_ctx_tensors|ggml_backend_alloc_ctx_tensors_from_buft|ggml_backend_alloc_ctx_tensors_from_buft_size|ggml_backend_buffer_clear|ggml_backend_buffer_free|ggml_backend_buffer_get_alignment|ggml_backend_buffer_get_alloc_size|ggml_backend_buffer_get_base|ggml_backend_buffer_get_max_size|ggml_backend_buffer_get_size|ggml_backend_buffer_get_type|ggml_backend_buffer_get_usage|ggml_backend_buffer_init_tensor|ggml_backend_buffer_is_host|ggml_backend_buffer_name|ggml_backend_buffer_reset|ggml_backend_buffer_set_usage|ggml_backend_buft_alloc_buffer|ggml_backend_buft_get_alignment|ggml_backend_buft_get_alloc_size|ggml_backend_buft_get_device|ggml_backend_buft_get_max_size|ggml_backend_buft_is_host|ggml_backend_buft_name|ggml_backend_compare_graph_backend|ggml_backend_cpu_buffer_from_ptr|ggml_backend_cpu_buffer_type|ggml_backend_cpu_init|ggml_backend_cpu_reg|ggml_backend_cpu_set_abort_callback|ggml_backend_cpu_set_n_threads|ggml_backend_cpu_set_threadpool|ggml_backend_cpu_set_use_ref|ggml_backend_dev_backend_reg|ggml_backend_dev_buffer_from_host_ptr|ggml_backend_dev_buffer_type|ggml_backend_dev_by_name|ggml_backend_dev_by_type|ggml_backend_dev_count|ggml_backend_dev_description|ggml_backend_dev_get|ggml_backend_dev_get_props|ggml_backend_dev_host_buffer_type|ggml_backend_dev_init|ggml_backend_dev_memory|ggml_backend_dev_name|ggml_backend_dev_offload_op|ggml_backend_dev_supports_buft|ggml_backend_dev_supports_op|ggml_backend_dev_type|ggml_backend_device_register|ggml_backend_event_free|ggml_backend_event_new|ggml_backend_event_record|ggml_backend_event_synchronize|ggml_backend_event_wait|ggml_backend_free|ggml_backend_get_alignment|ggml_backend_get_default_buffer_type|ggml_backend_get_device|ggml_backend_get_max_size|ggml_backend_graph_compute|ggml_backend_graph_compute_async|ggml_backend_graph_plan_compute|ggml_backend_graph_plan_create|ggml_backend_graph_plan_free|ggml_backend_guid|ggml_backend_init_best|ggml_backend_init_by_name|ggml_backend_init_by_type|ggml_backend_is_cpu|ggml_backend_load|ggml_backend_load_all|ggml_backend_load_all_from_path|ggml_backend_meta_device|ggml_backend_meta_split_axis_name|ggml_backend_name|ggml_backend_offload_op|ggml_backend_reg_by_name|ggml_backend_reg_count|ggml_backend_reg_dev_count|ggml_backend_reg_dev_get|ggml_backend_reg_get|ggml_backend_reg_get_proc_address|ggml_backend_reg_name|ggml_backend_register|ggml_backend_sched_alloc_graph|ggml_backend_sched_free|ggml_backend_sched_get_backend|ggml_backend_sched_get_buffer_size|ggml_backend_sched_get_buffer_type|ggml_backend_sched_get_n_backends|ggml_backend_sched_get_n_copies|ggml_backend_sched_get_n_splits|ggml_backend_sched_get_tensor_backend|ggml_backend_sched_graph_compute|ggml_backend_sched_graph_compute_async|ggml_backend_sched_new|ggml_backend_sched_reserve|ggml_backend_sched_reserve_size|ggml_backend_sched_reset|ggml_backend_sched_set_eval_callback|ggml_backend_sched_set_tensor_backend|ggml_backend_sched_split_graph|ggml_backend_sched_synchronize|ggml_backend_supports_buft|ggml_backend_supports_op|ggml_backend_synchronize|ggml_backend_tensor_alloc|ggml_backend_tensor_copy|ggml_backend_tensor_copy_async|ggml_backend_tensor_get|ggml_backend_tensor_get_2d|ggml_backend_tensor_get_2d_async|ggml_backend_tensor_get_async|ggml_backend_tensor_memset|ggml_backend_tensor_set|ggml_backend_tensor_set_2d|ggml_backend_tensor_set_2d_async|ggml_backend_tensor_set_async|ggml_backend_unload|ggml_backend_view_init|ggml_bf16_to_fp32_row|ggml_blck_size|ggml_build_backward_expand|ggml_build_forward_expand|ggml_build_forward_order|ggml_build_forward_select|ggml_can_repeat|ggml_cast|ggml_ceil|ggml_ceil_inplace|ggml_clamp|ggml_clamp_inplace|ggml_col2im_1d|ggml_commit|ggml_concat|ggml_cont|ggml_cont_1d|ggml_cont_2d|ggml_cont_3d|ggml_cont_4d|ggml_conv_1d|ggml_conv_1d_dw|ggml_conv_1d_dw_ph|ggml_conv_1d_ph|ggml_conv_2d|ggml_conv_2d_direct|ggml_conv_2d_dw|ggml_conv_2d_dw_direct|ggml_conv_2d_s1_ph|ggml_conv_2d_sk_p0|ggml_conv_3d|ggml_conv_3d_direct|ggml_conv_transpose_1d|ggml_conv_transpose_2d_p0|ggml_cos|ggml_cos_inplace|ggml_count_equal|ggml_cpu_bf16_to_fp32|ggml_cpu_fp16_to_fp32|ggml_cpu_fp32_to_bf16|ggml_cpu_fp32_to_fp16|ggml_cpu_fp32_to_fp32|ggml_cpu_fp32_to_i32|ggml_cpu_get_rvv_vlen|ggml_cpu_get_sve_cnt|ggml_cpu_has_amx_int8|ggml_cpu_has_arm_fma|ggml_cpu_has_avx|ggml_cpu_has_avx2|ggml_cpu_has_avx512|ggml_cpu_has_avx512_bf16|ggml_cpu_has_avx512_vbmi|ggml_cpu_has_avx512_vnni|ggml_cpu_has_avx_vnni|ggml_cpu_has_bmi2|ggml_cpu_has_dotprod|ggml_cpu_has_f16c|ggml_cpu_has_fma|ggml_cpu_has_fp16_va|ggml_cpu_has_llamafile|ggml_cpu_has_matmul_int8|ggml_cpu_has_neon|ggml_cpu_has_riscv_v|ggml_cpu_has_sme|ggml_cpu_has_sme2|ggml_cpu_has_sse3|ggml_cpu_has_ssse3|ggml_cpu_has_sve|ggml_cpu_has_vsx|ggml_cpu_has_vxe|ggml_cpu_has_wasm_simd|ggml_cpu_init|ggml_cpy|ggml_cross_entropy_loss|ggml_cross_entropy_loss_back|ggml_cumsum|ggml_custom_4d|ggml_custom_inplace|ggml_cycles|ggml_cycles_per_ms|ggml_diag|ggml_diag_mask_inf|ggml_diag_mask_inf_inplace|ggml_diag_mask_zero|ggml_diag_mask_zero_inplace|ggml_div|ggml_div_inplace|ggml_dsv4_hc_comb|ggml_dsv4_hc_post|ggml_dsv4_hc_pre|ggml_dup|ggml_dup_inplace|ggml_dup_tensor|ggml_element_size|ggml_elu|ggml_elu_inplace|ggml_exp|ggml_exp_inplace|ggml_expm1|ggml_expm1_inplace|ggml_fill|ggml_fill_inplace|ggml_flash_attn_back|ggml_flash_attn_ext|ggml_flash_attn_ext_add_sinks|ggml_flash_attn_ext_get_prec|ggml_flash_attn_ext_set_n_kv_max|ggml_floor|ggml_floor_inplace|ggml_fp16_to_fp32|ggml_fp16_to_fp32_row|ggml_fp32_to_bf16_row|ggml_fp32_to_bf16_row_ref|ggml_fp32_to_fp16|ggml_fp32_to_fp16_row|ggml_free|ggml_ftype_to_ggml_type|ggml_gallocr_alloc_graph|ggml_gallocr_free|ggml_gallocr_get_buffer_size|ggml_gallocr_new|ggml_gallocr_new_n|ggml_gallocr_reserve|ggml_gallocr_reserve_n|ggml_gallocr_reserve_n_size|ggml_gated_delta_net|ggml_gated_linear_attn|ggml_geglu|ggml_geglu_erf|ggml_geglu_erf_split|ggml_geglu_erf_swapped|ggml_geglu_quick|ggml_geglu_quick_split|ggml_geglu_quick_swapped|ggml_geglu_split|ggml_geglu_swapped|ggml_gelu|ggml_gelu_erf|ggml_gelu_erf_inplace|ggml_gelu_inplace|ggml_gelu_quick|ggml_gelu_quick_inplace|ggml_get_data|ggml_get_data_f32|ggml_get_f32_1d|ggml_get_f32_nd|ggml_get_first_tensor|ggml_get_glu_op|ggml_get_i32_1d|ggml_get_i32_nd|ggml_get_max_tensor_size|ggml_get_mem_buffer|ggml_get_mem_size|ggml_get_name|ggml_get_next_tensor|ggml_get_no_alloc|ggml_get_rel_pos|ggml_get_rows|ggml_get_rows_back|ggml_get_tensor|ggml_get_type_traits|ggml_get_type_traits_cpu|ggml_get_unary_op|ggml_glu|ggml_glu_op_name|ggml_glu_split|ggml_graph_add_node|ggml_graph_clear|ggml_graph_compute|ggml_graph_compute_with_ctx|ggml_graph_cpy|ggml_graph_dump_dot|ggml_graph_dup|ggml_graph_get_grad|ggml_graph_get_grad_acc|ggml_graph_get_tensor|ggml_graph_n_nodes|ggml_graph_node|ggml_graph_nodes|ggml_graph_overhead|ggml_graph_overhead_custom|ggml_graph_print|ggml_graph_reset|ggml_graph_size|ggml_group_norm|ggml_group_norm_inplace|ggml_guid_matches|ggml_hardsigmoid|ggml_hardswish|ggml_im2col|ggml_im2col_3d|ggml_im2col_back|ggml_interpolate|ggml_is_3d|ggml_is_contiguous|ggml_is_contiguous_0|ggml_is_contiguous_1|ggml_is_contiguous_2|ggml_is_contiguous_channels|ggml_is_contiguous_rows|ggml_is_contiguous_to_1|ggml_is_contiguous_to_2|ggml_is_contiguous_to_3|ggml_is_contiguously_allocated|ggml_is_empty|ggml_is_matrix|ggml_is_numa|ggml_is_permuted|ggml_is_quantized|ggml_is_scalar|ggml_is_transposed|ggml_is_vector|ggml_is_view|ggml_l2_norm|ggml_l2_norm_inplace|ggml_leaky_relu|ggml_lightning_indexer|ggml_log|ggml_log_get|ggml_log_inplace|ggml_log_set|ggml_map_custom1|ggml_map_custom1_inplace|ggml_map_custom2|ggml_map_custom2_inplace|ggml_map_custom3|ggml_map_custom3_inplace|ggml_mean|ggml_mul|ggml_mul_inplace|ggml_mul_mat|ggml_mul_mat_id|ggml_mul_mat_set_hint|ggml_n_dims|ggml_nbytes|ggml_nbytes_pad|ggml_neg|ggml_neg_inplace|ggml_nelements|ggml_new_buffer|ggml_new_f32|ggml_new_graph|ggml_new_graph_custom|ggml_new_i32|ggml_new_tensor|ggml_new_tensor_1d|ggml_new_tensor_2d|ggml_new_tensor_3d|ggml_new_tensor_4d|ggml_norm|ggml_norm_inplace|ggml_nrows|ggml_numa_init|ggml_op_desc|ggml_op_name|ggml_op_symbol|ggml_opt_step_adamw|ggml_opt_step_sgd|ggml_out_prod|ggml_pad|ggml_pad_circular|ggml_pad_ext|ggml_pad_ext_circular|ggml_pad_reflect_1d|ggml_permute|ggml_pool_1d|ggml_pool_2d|ggml_pool_2d_back|ggml_prec_set_acc|ggml_prec_set_src|ggml_print_object|ggml_print_objects|ggml_quantize_chunk|ggml_quantize_free|ggml_quantize_init|ggml_quantize_requires_imatrix|ggml_reglu|ggml_reglu_split|ggml_reglu_swapped|ggml_relu|ggml_relu_inplace|ggml_repeat|ggml_repeat_4d|ggml_repeat_back|ggml_reset|ggml_reshape|ggml_reshape_1d|ggml_reshape_2d|ggml_reshape_3d|ggml_reshape_4d|ggml_rms_norm|ggml_rms_norm_back|ggml_rms_norm_inplace|ggml_roll|ggml_rope|ggml_rope_ext|ggml_rope_ext_back|ggml_rope_ext_inplace|ggml_rope_inplace|ggml_rope_multi|ggml_rope_multi_back|ggml_rope_multi_inplace|ggml_rope_set_offset|ggml_rope_yarn_corr_dims|ggml_round|ggml_round_inplace|ggml_row_size|ggml_rwkv_wkv6|ggml_rwkv_wkv7|ggml_scale|ggml_scale_bias|ggml_scale_bias_inplace|ggml_scale_inplace|ggml_set|ggml_set_1d|ggml_set_1d_inplace|ggml_set_2d|ggml_set_2d_inplace|ggml_set_abort_callback|ggml_set_f32|ggml_set_f32_1d|ggml_set_f32_nd|ggml_set_i32|ggml_set_i32_1d|ggml_set_i32_nd|ggml_set_inplace|ggml_set_input|ggml_set_loss|ggml_set_name|ggml_set_no_alloc|ggml_set_output|ggml_set_param|ggml_set_rows|ggml_set_zero|ggml_sgn|ggml_sgn_inplace|ggml_sigmoid|ggml_sigmoid_inplace|ggml_silu|ggml_silu_back|ggml_silu_inplace|ggml_sin|ggml_sin_inplace|ggml_soft_max|ggml_soft_max_add_sinks|ggml_soft_max_ext|ggml_soft_max_ext_back|ggml_soft_max_ext_back_inplace|ggml_soft_max_ext_inplace|ggml_soft_max_inplace|ggml_softplus|ggml_softplus_inplace|ggml_solve_tri|ggml_sqr|ggml_sqr_inplace|ggml_sqrt|ggml_sqrt_inplace|ggml_ssm_conv|ggml_ssm_scan|ggml_status_to_string|ggml_step|ggml_step_inplace|ggml_sub|ggml_sub_inplace|ggml_sum|ggml_sum_rows|ggml_swiglu|ggml_swiglu_clamp|ggml_swiglu_oai|ggml_swiglu_split|ggml_swiglu_swapped|ggml_tallocr_alloc|ggml_tanh|ggml_tanh_inplace|ggml_tensor_overhead|ggml_threadpool_free|ggml_threadpool_new|ggml_threadpool_params_init|ggml_threadpool_params_match|ggml_threadpool_pause|ggml_threadpool_resume|ggml_time_init|ggml_time_ms|ggml_time_us|ggml_timestep_embedding|ggml_top_k|ggml_transpose|ggml_tri|ggml_trunc|ggml_trunc_inplace|ggml_type_name|ggml_type_size|ggml_unary|ggml_unary_inplace|ggml_unary_op_name|ggml_unravel_index|ggml_upscale|ggml_used_mem|ggml_validate_row_data|ggml_version|ggml_view_1d|ggml_view_2d|ggml_view_3d|ggml_view_4d|ggml_view_tensor|ggml_win_part|ggml_win_unpart|ggml_xielu|gguf_add_tensor|gguf_find_key|gguf_find_tensor|gguf_free|gguf_get_alignment|gguf_get_arr_data|gguf_get_arr_n|gguf_get_arr_str|gguf_get_arr_type|gguf_get_data_offset|gguf_get_key|gguf_get_kv_type|gguf_get_meta_data|gguf_get_meta_size|gguf_get_n_kv|gguf_get_n_tensors|gguf_get_tensor_name|gguf_get_tensor_ne|gguf_get_tensor_offset|gguf_get_tensor_size|gguf_get_tensor_type|gguf_get_val_bool|gguf_get_val_data|gguf_get_val_f32|gguf_get_val_f64|gguf_get_val_i16|gguf_get_val_i32|gguf_get_val_i64|gguf_get_val_i8|gguf_get_val_str|gguf_get_val_u16|gguf_get_val_u32|gguf_get_val_u64|gguf_get_val_u8|gguf_get_version|gguf_init_empty|gguf_remove_key|gguf_set_arr_data|gguf_set_arr_str|gguf_set_kv|gguf_set_tensor_data|gguf_set_tensor_type|gguf_set_val_bool|gguf_set_val_f32|gguf_set_val_f64|gguf_set_val_i16|gguf_set_val_i32|gguf_set_val_i64|gguf_set_val_i8|gguf_set_val_str|gguf_set_val_u16|gguf_set_val_u32|gguf_set_val_u64|gguf_set_val_u8|gguf_type_name|gguf_write_to_file|gguf_write_to_file_ptr|load_imatrix|new_adetailer_ctx|new_sd_ctx|new_upscaler_ctx|new_video_upscaler_ctx|save_imatrix|sd_add_rpc_servers|sd_browser_bf16_retention_version|sd_cache_params_init|sd_commit|sd_control_type_name|sd_ctx_get_memory_info|sd_ctx_get_params|sd_ctx_get_runtime_info|sd_ctx_has_control_net|sd_ctx_load_control_net|sd_ctx_params_init|sd_ctx_params_to_str|sd_ctx_supports_image_generation|sd_ctx_supports_video_generation|sd_ctx_unload_control_net|sd_get_default_sample_method|sd_get_default_scheduler|sd_get_model_version_name|sd_get_num_physical_cores|sd_get_system_info|sd_hires_params_init|sd_hires_upscaler_name|sd_img_gen_params_init|sd_img_gen_params_to_str|sd_list_devices|sd_lora_apply_mode_name|sd_prediction_name|sd_preview_name|sd_rng_type_name|sd_sample_method_name|sd_sample_params_init|sd_sample_params_to_str|sd_scheduler_name|sd_set_backend_eval_callback|sd_set_generation_progress_callback|sd_set_graph_diagnostics|sd_set_log_callback|sd_set_progress_callback|sd_type_name|sd_version|sd_vid_gen_params_init|sd_video_upscale_params_init|sd_video_upscaler_ctx_params_init|sdc_test_bf16_weights|sdc_test_conv3d_bias|sdc_test_qwen_timestep|sdc_test_webgpu_performance|str_to_lora_apply_mode|str_to_prediction|str_to_preview|str_to_rng_type|str_to_sample_method|str_to_scheduler|str_to_sd_control_type|str_to_sd_hires_upscaler|str_to_sd_type|upscale_video|main|__main_argc_argv)$/;
        Asyncify.asyncExports = new Set();
        var ret = {};
        for (let [x, original] of Object.entries(exports)) {
          if (typeof original == 'function') {
            // Wrap all exports with a promising WebAssembly function.
            let isAsyncifyExport = exportPattern.test(x);
            if (isAsyncifyExport) {
              Asyncify.asyncExports.add(original);
              original = Asyncify.makeAsyncFunction(original);
            }
            ret[x] = original;
          } else {
            ret[x] = original;
          }
        }
        return ret;
      },
  asyncExports:null,
  isAsyncExport(func) {
        return Asyncify.asyncExports?.has(func);
      },
  handleAsync:async (startAsync) => {
        
        try {
          return await startAsync();
        } finally {
          
        }
      },
  handleSleep:(startAsync) => Asyncify.handleAsync(() => new Promise(startAsync)),
  makeAsyncFunction(original) {
        return WebAssembly.promising(original);
      },
  };



  var getCFunc = (ident) => {
      var func = Module['_' + ident]; // closure exported function
      assert(func, `Cannot call unknown function ${ident}, make sure it is exported`);
      return func;
    };
  
  var writeArrayToMemory = (array, buffer) => {
      assert(array.length >= 0, 'writeArrayToMemory array must have a length (should be an array or typed array)')
      HEAP8.set(array, buffer);
    };
  
  
  
  
  
  
    /**
   * @param {string|null=} returnType
   * @param {Array=} argTypes
   * @param {Array=} args
   * @param {Object=} opts
   */
  var ccall = (ident, returnType, argTypes, args, opts) => {
      // For fast lookup of conversion functions
      var toC = {
        'pointer': (p) => BigInt(p),
        'string': (str) => {
          var ret = 0;
          if (str !== null && str !== undefined && str !== 0) { // null string
            ret = stringToUTF8OnStack(str);
          }
          return BigInt(ret);
        },
        'array': (arr) => {
          var ret = stackAlloc(arr.length);
          writeArrayToMemory(arr, ret);
          return BigInt(ret);
        }
      };
  
      function convertReturnValue(ret) {
        if (returnType === 'string') {
          return UTF8ToString(Number(ret));
        }
        if (returnType === 'pointer') return Number(ret);
        if (returnType === 'boolean') return Boolean(ret);
        return ret;
      }
  
      var func = getCFunc(ident);
      var cArgs = [];
      var stack = 0;
      assert(returnType !== 'array', 'return type should not be "array"');
      if (args) {
        for (var i = 0; i < args.length; i++) {
          var converter = toC[argTypes[i]];
          if (converter) {
            if (!stack) stack = stackSave();
            cArgs[i] = converter(args[i]);
          } else {
            cArgs[i] = args[i];
          }
        }
      }
      var ret = func(...cArgs);
      function onDone(ret) {
        if (stack) stackRestore(stack);
        return convertReturnValue(ret);
      }
    var asyncMode = opts?.async;
  
      if (asyncMode) return ret.then(onDone);
  
      ret = onDone(ret);
      return ret;
    };

  
  var updateTableMap = (offset, count) => {
      if (functionsInTableMap) {
        for (var i = offset; i < offset + count; i++) {
          var item = getWasmTableEntry(i);
          // Ignore null values.
          if (item) {
            functionsInTableMap.set(item, i);
          }
        }
      }
    };
  
  var functionsInTableMap;
  
  var getFunctionAddress = (func) => {
      // First, create the map if this is the first use.
      if (!functionsInTableMap) {
        functionsInTableMap = new WeakMap();
        updateTableMap(0, Number(wasmTable.length));
      }
      return functionsInTableMap.get(func) || 0;
    };
  
  
  var freeTableIndexes = [];
  
  var getEmptyTableSlot = () => {
      // Reuse a free index if there is one, otherwise grow.
      if (freeTableIndexes.length) {
        return freeTableIndexes.pop();
      }
      try {
        // Grow the table
        return wasmTable['grow'](1n);
      } catch (err) {
        if (!(err instanceof RangeError)) {
          throw err;
        }
        abort('Unable to grow wasm table. Set ALLOW_TABLE_GROWTH.');
      }
    };
  
  
  var setWasmTableEntry = (idx, func) => {
      /** @suppress {checkTypes} */
      wasmTable.set(BigInt(idx), func);
      // With ABORT_ON_WASM_EXCEPTIONS wasmTable.get is overridden to return wrapped
      // functions so we need to call it here to retrieve the potential wrapper correctly
      // instead of just storing 'func' directly into wasmTableMirror
      /** @suppress {checkTypes} */
      wasmTableMirror[idx] = wasmTable.get(BigInt(idx));
    };
  
  var uleb128EncodeWithLen = (arr) => {
      const n = arr.length;
      assert(n < 16384);
      // Note: this LEB128 length encoding produces extra byte for n < 128,
      // but we don't care as it's only used in a temporary representation.
      return [(n % 128) | 128, n >> 7, ...arr];
    };
  
  
  var wasmTypeCodes = {
      'i': 0x7f, // i32
      'p': 0x7e, // i64
      'j': 0x7e, // i64
      'f': 0x7d, // f32
      'd': 0x7c, // f64
      'e': 0x6f, // externref
    };
  var generateTypePack = (types) => uleb128EncodeWithLen(Array.from(types, (type) => {
      var code = wasmTypeCodes[type];
      assert(code, `invalid signature char: ${type}`);
      return code;
    }));
  var convertJsFunctionToWasm = (func, sig) => {
      // TODO: If the type reflection proposal ever makes progress we can use
      // it here instead of creatign a new module.
      var bytes = Uint8Array.of(
        0x00, 0x61, 0x73, 0x6d, // magic ("\0asm")
        0x01, 0x00, 0x00, 0x00, // version: 1
        0x01, // Type section code
          // The module is static, with the exception of the type section, which is
          // generated based on the signature passed in.
          ...uleb128EncodeWithLen([
            0x01, // count: 1
            0x60 /* form: func */,
            // param types
            ...generateTypePack(sig.slice(1)),
            // return types (for now only supporting [] if `void` and single [T] otherwise)
            ...generateTypePack(sig[0] === 'v' ? '' : sig[0])
          ]),
        // The rest of the module is static
        0x02, 0x07, // import section
          // (import "e" "f" (func 0 (type 0)))
          0x01, 0x01, 0x65, 0x01, 0x66, 0x00, 0x00,
        0x07, 0x05, // export section
          // (export "f" (func 0 (type 0)))
          0x01, 0x01, 0x66, 0x00, 0x00,
      );
  
      // We can compile this wasm module synchronously because it is very small.
      // This accepts an import (at "e.f"), that it reroutes to an export (at "f")
      var module = new WebAssembly.Module(bytes);
      var instance = new WebAssembly.Instance(module, { 'e': { 'f': func } });
      var wrappedFunc = instance.exports['f'];
      return wrappedFunc;
    };
  /** @param {string=} sig */
  var addFunction = (func, sig) => {
      assert(typeof func != 'undefined');
      // Check if the function is already in the table, to ensure each function
      // gets a unique index.
      var rtn = getFunctionAddress(func);
      if (rtn) {
        return rtn;
      }
  
      // It's not in the table, add it now.
  
      var ret = getEmptyTableSlot();
  
      // Set the new value.
      try {
        // Attempting to call this with JS function will cause table.set() to fail
        setWasmTableEntry(ret, func);
      } catch (err) {
        if (!(err instanceof TypeError)) {
          throw err;
        }
        assert(typeof sig != 'undefined', 'Missing signature argument to addFunction: ' + func);
        var wrapped = convertJsFunctionToWasm(func, sig);
        setWasmTableEntry(ret, wrapped);
      }
  
      functionsInTableMap.set(func, ret);
  
      return ret;
    };

  
  
  
  
  var removeFunction = (index) => {
      functionsInTableMap.delete(getWasmTableEntry(index));
      setWasmTableEntry(index, null);
      freeTableIndexes.push(index);
    };


  var FS_createPath = (...args) => FS.createPath(...args);



  var FS_unlink = (...args) => FS.unlink(...args);

  var FS_createLazyFile = (...args) => FS.createLazyFile(...args);

  var FS_createDevice = (...args) => FS.createDevice(...args);



  FS.createPreloadedFile = FS_createPreloadedFile;
  FS.preloadFile = FS_preloadFile;
  FS.staticInit();;
// End JS library code

// include: postlibrary.js
// This file is included after the automatically-generated JS library code
// but before the wasm module is created.

{

  // Begin ATMODULES hooks
  
if (Module['print']) out = Module['print'];
if (Module['printErr']) err = Module['printErr'];
if (Module['wasmBinary']) wasmBinary = Module['wasmBinary'];
  // End ATMODULES hooks

  checkIncomingModuleAPI();

  
  

  // Assertions on removed incoming Module JS APIs.
  assert(typeof Module['memoryInitializerPrefixURL'] == 'undefined', 'Module.memoryInitializerPrefixURL option was removed, use Module.locateFile instead');
  assert(typeof Module['pthreadMainPrefixURL'] == 'undefined', 'Module.pthreadMainPrefixURL option was removed, use Module.locateFile instead');
  assert(typeof Module['cdInitializerPrefixURL'] == 'undefined', 'Module.cdInitializerPrefixURL option was removed, use Module.locateFile instead');
  assert(typeof Module['filePackagePrefixURL'] == 'undefined', 'Module.filePackagePrefixURL option was removed, use Module.locateFile instead');
  assert(typeof Module['read'] == 'undefined', 'Module.read option was removed');
  assert(typeof Module['readAsync'] == 'undefined', 'Module.readAsync option was removed (modify readAsync in JS)');
  assert(typeof Module['readBinary'] == 'undefined', 'Module.readBinary option was removed (modify readBinary in JS)');
  assert(typeof Module['setWindowTitle'] == 'undefined', 'Module.setWindowTitle option was removed (modify emscripten_set_window_title in JS)');
  assert(typeof Module['TOTAL_MEMORY'] == 'undefined', 'Module.TOTAL_MEMORY has been renamed Module.INITIAL_MEMORY');
  assert(typeof Module['ENVIRONMENT'] == 'undefined', 'Module.ENVIRONMENT has been deprecated. To force the environment, use the ENVIRONMENT compile-time option (for example, -sENVIRONMENT=web or -sENVIRONMENT=node)');
  assert(typeof Module['STACK_SIZE'] == 'undefined', 'STACK_SIZE can no longer be set at runtime.  Use -sSTACK_SIZE at link time')
  // If memory is defined in wasm, the user can't provide it, or set INITIAL_MEMORY
  assert(typeof Module['wasmMemory'] == 'undefined', 'Use of `wasmMemory` detected.  Use -sIMPORTED_MEMORY to define wasmMemory externally');
  assert(typeof Module['INITIAL_MEMORY'] == 'undefined', 'Detected runtime INITIAL_MEMORY setting.  Use -sIMPORTED_MEMORY to define wasmMemory dynamically');

}

// Begin runtime exports
  Module['addRunDependency'] = addRunDependency;
  Module['removeRunDependency'] = removeRunDependency;
  Module['ccall'] = ccall;
  Module['addFunction'] = addFunction;
  Module['removeFunction'] = removeFunction;
  Module['UTF8ToString'] = UTF8ToString;
  Module['FS_preloadFile'] = FS_preloadFile;
  Module['FS_unlink'] = FS_unlink;
  Module['FS_createPath'] = FS_createPath;
  Module['FS_createDevice'] = FS_createDevice;
  Module['FS'] = FS;
  Module['FS_createDataFile'] = FS_createDataFile;
  Module['FS_createLazyFile'] = FS_createLazyFile;
  var missingLibrarySymbols = [
  'writeI53ToI64Clamped',
  'writeI53ToI64Signaling',
  'writeI53ToU64Clamped',
  'writeI53ToU64Signaling',
  'convertI32PairToI53',
  'convertI32PairToI53Checked',
  'convertU32PairToI53',
  'getTempRet0',
  'setTempRet0',
  'withStackSave',
  'inetPton4',
  'inetNtop4',
  'inetPton6',
  'inetNtop6',
  'readSockaddr',
  'writeSockaddr',
  'readEmAsmArgs',
  'jstoi_q',
  'autoResumeAudioContext',
  'getDynCaller',
  'dynCall',
  'asmjsMangle',
  'HandleAllocator',
  'addOnPreRun',
  'addOnInit',
  'addOnPostCtor',
  'addOnPreMain',
  'addOnExit',
  'addOnPostRun',
  'STACK_SIZE',
  'STACK_ALIGN',
  'POINTER_SIZE',
  'ASSERTIONS',
  'cwrap',
  'setValue',
  'getValue',
  'intArrayToString',
  'AsciiToString',
  'stringToAscii',
  'UTF16ToString',
  'stringToUTF16',
  'lengthBytesUTF16',
  'UTF32ToString',
  'stringToUTF32',
  'lengthBytesUTF32',
  'registerKeyEventCallback',
  'maybeCStringToJsString',
  'findEventTarget',
  'getBoundingClientRect',
  'fillMouseEventData',
  'registerMouseEventCallback',
  'registerWheelEventCallback',
  'registerUiEventCallback',
  'registerFocusEventCallback',
  'fillDeviceOrientationEventData',
  'registerDeviceOrientationEventCallback',
  'fillDeviceMotionEventData',
  'registerDeviceMotionEventCallback',
  'screenOrientation',
  'fillOrientationChangeEventData',
  'registerOrientationChangeEventCallback',
  'fillFullscreenChangeEventData',
  'registerFullscreenChangeEventCallback',
  'callCanvasResizedCallback',
  'JSEvents_requestFullscreen',
  'JSEvents_resizeCanvasForFullscreen',
  'registerRestoreOldStyle',
  'hideEverythingExceptGivenElement',
  'restoreHiddenElements',
  'setLetterbox',
  'currentFullscreenStrategy',
  'softFullscreenResizeWebGLRenderTarget',
  'doRequestFullscreen',
  'fillPointerlockChangeEventData',
  'registerPointerlockChangeEventCallback',
  'registerPointerlockErrorEventCallback',
  'requestPointerLock',
  'fillVisibilityChangeEventData',
  'registerVisibilityChangeEventCallback',
  'registerTouchEventCallback',
  'fillGamepadEventData',
  'registerGamepadEventCallback',
  'registerBeforeUnloadEventCallback',
  'fillBatteryEventData',
  'registerBatteryEventCallback',
  'setCanvasElementSize',
  'getCanvasElementSize',
  'jsStackTrace',
  'getCallstack',
  'convertPCtoSourceLocation',
  'wasiRightsToMuslOFlags',
  'wasiOFlagsToMuslOFlags',
  'safeSetTimeout',
  'setImmediateWrapped',
  'safeRequestAnimationFrame',
  'clearImmediateWrapped',
  'registerPostMainLoop',
  'registerPreMainLoop',
  'getPromise',
  'makePromise',
  'addPromise',
  'idsToPromises',
  'makePromiseCallback',
  'Browser_asyncPrepareDataCounter',
  'arraySum',
  'addDays',
  'getSocketFromFD',
  'getSocketAddress',
  'FS_mkdirTree',
  '_setNetworkCallback',
  'heapObjectForWebGLType',
  'toTypedArrayIndex',
  'webgl_enable_ANGLE_instanced_arrays',
  'webgl_enable_OES_vertex_array_object',
  'webgl_enable_WEBGL_draw_buffers',
  'webgl_enable_WEBGL_multi_draw',
  'webgl_enable_EXT_polygon_offset_clamp',
  'webgl_enable_EXT_clip_control',
  'webgl_enable_WEBGL_polygon_mode',
  'emscriptenWebGLGet',
  'computeUnpackAlignedImageSize',
  'colorChannelsInGlTextureFormat',
  'emscriptenWebGLGetTexPixelData',
  'emscriptenWebGLGetUniform',
  'webglGetProgramUniformLocation',
  'webglGetUniformLocation',
  'webglPrepareUniformLocationsBeforeFirstUse',
  'webglGetLeftBracePos',
  'emscriptenWebGLGetVertexAttrib',
  '__glGetActiveAttribOrUniform',
  'writeGLArray',
  'registerWebGlEventCallback',
  'writeStringToMemory',
  'writeAsciiToMemory',
  'allocateUTF8',
  'allocateUTF8OnStack',
  'demangle',
  'stackTrace',
  'getNativeTypeSize',
];
missingLibrarySymbols.forEach(missingLibrarySymbol)

  var unexportedSymbols = [
  'run',
  'out',
  'err',
  'callMain',
  'abort',
  'wasmExports',
  'writeStackCookie',
  'checkStackCookie',
  'writeI53ToI64',
  'readI53FromI64',
  'readI53FromU64',
  'INT53_MAX',
  'INT53_MIN',
  'bigintToI53Checked',
  'HEAP8',
  'HEAP16',
  'HEAPU16',
  'HEAP32',
  'HEAPU32',
  'HEAPF32',
  'HEAPF64',
  'HEAP64',
  'HEAPU64',
  'stackSave',
  'stackRestore',
  'stackAlloc',
  'createNamedFunction',
  'ptrToString',
  'zeroMemory',
  'exitJS',
  'getHeapMax',
  'growMemory',
  'ENV',
  'ERRNO_CODES',
  'strError',
  'DNS',
  'Protocols',
  'Sockets',
  'timers',
  'warnOnce',
  'readEmAsmArgsArray',
  'getExecutableName',
  'handleException',
  'keepRuntimeAlive',
  'runtimeKeepalivePush',
  'runtimeKeepalivePop',
  'callUserCallback',
  'maybeExit',
  'asyncLoad',
  'alignMemory',
  'mmapAlloc',
  'wasmTable',
  'wasmMemory',
  'getUniqueRunDependency',
  'noExitRuntime',
  'convertJsFunctionToWasm',
  'freeTableIndexes',
  'functionsInTableMap',
  'getEmptyTableSlot',
  'updateTableMap',
  'getFunctionAddress',
  'PATH',
  'PATH_FS',
  'UTF8Decoder',
  'UTF8ArrayToString',
  'stringToUTF8Array',
  'stringToUTF8',
  'lengthBytesUTF8',
  'intArrayFromString',
  'UTF16Decoder',
  'stringToNewUTF8',
  'stringToUTF8OnStack',
  'writeArrayToMemory',
  'JSEvents',
  'specialHTMLTargets',
  'findCanvasEventTarget',
  'restoreOldWindowedStyle',
  'UNWIND_CACHE',
  'ExitStatus',
  'getEnvStrings',
  'checkWasiClock',
  'doReadv',
  'doWritev',
  'initRandomFill',
  'randomFill',
  'emSetImmediate',
  'emClearImmediate_deps',
  'emClearImmediate',
  'promiseMap',
  'getExceptionMessageCommon',
  'getCppExceptionTag',
  'getCppExceptionThrownObjectFromWebAssemblyException',
  'incrementUncaughtExceptionCount',
  'decrementUncaughtExceptionCount',
  'incrementExceptionRefcount',
  'decrementExceptionRefcount',
  'getExceptionMessage',
  'Browser',
  'requestFullscreen',
  'setCanvasSize',
  'getUserMedia',
  'createContext',
  'getPreloadedImageData__data',
  'wget',
  'MONTH_DAYS_REGULAR',
  'MONTH_DAYS_LEAP',
  'MONTH_DAYS_REGULAR_CUMULATIVE',
  'MONTH_DAYS_LEAP_CUMULATIVE',
  'isLeapYear',
  'ydayFromDate',
  'SYSCALLS',
  'preloadPlugins',
  'FS_createPreloadedFile',
  'FS_modeStringToFlags',
  'FS_getMode',
  'FS_fileDataToTypedArray',
  'FS_stdin_getChar_buffer',
  'FS_stdin_getChar',
  'FS_readFile',
  'FS_root',
  'FS_mounts',
  'FS_devices',
  'FS_streams',
  'FS_nextInode',
  'FS_nameTable',
  'FS_currentPath',
  'FS_initialized',
  'FS_ignorePermissions',
  'FS_filesystems',
  'FS_syncFSRequests',
  'FS_lookupPath',
  'FS_getPath',
  'FS_hashName',
  'FS_hashAddNode',
  'FS_hashRemoveNode',
  'FS_lookupNode',
  'FS_createNode',
  'FS_destroyNode',
  'FS_isRoot',
  'FS_isMountpoint',
  'FS_isFile',
  'FS_isDir',
  'FS_isLink',
  'FS_isChrdev',
  'FS_isBlkdev',
  'FS_isFIFO',
  'FS_isSocket',
  'FS_flagsToPermissionString',
  'FS_nodePermissions',
  'FS_mayLookup',
  'FS_mayCreate',
  'FS_mayDelete',
  'FS_mayOpen',
  'FS_checkOpExists',
  'FS_nextfd',
  'FS_getStreamChecked',
  'FS_getStream',
  'FS_createStream',
  'FS_closeStream',
  'FS_dupStream',
  'FS_doSetAttr',
  'FS_chrdev_stream_ops',
  'FS_major',
  'FS_minor',
  'FS_makedev',
  'FS_registerDevice',
  'FS_getDevice',
  'FS_getMounts',
  'FS_syncfs',
  'FS_mount',
  'FS_unmount',
  'FS_lookup',
  'FS_mknod',
  'FS_statfs',
  'FS_statfsStream',
  'FS_statfsNode',
  'FS_create',
  'FS_mkdir',
  'FS_mkdev',
  'FS_symlink',
  'FS_link',
  'FS_rename',
  'FS_rmdir',
  'FS_readdir',
  'FS_readlink',
  'FS_stat',
  'FS_fstat',
  'FS_lstat',
  'FS_doChmod',
  'FS_chmod',
  'FS_lchmod',
  'FS_fchmod',
  'FS_doChown',
  'FS_chown',
  'FS_lchown',
  'FS_fchown',
  'FS_doTruncate',
  'FS_truncate',
  'FS_ftruncate',
  'FS_utime',
  'FS_open',
  'FS_close',
  'FS_isClosed',
  'FS_llseek',
  'FS_read',
  'FS_write',
  'FS_mmap',
  'FS_msync',
  'FS_ioctl',
  'FS_writeFile',
  'FS_cwd',
  'FS_chdir',
  'FS_createDefaultDirectories',
  'FS_createDefaultDevices',
  'FS_createSpecialDirectories',
  'FS_createStandardStreams',
  'FS_staticInit',
  'FS_init',
  'FS_quit',
  'FS_findObject',
  'FS_analyzePath',
  'FS_createFile',
  'FS_forceLoadFile',
  'MEMFS',
  'TTY',
  'PIPEFS',
  'SOCKFS',
  'tempFixedLengthArray',
  'miniTempWebGLFloatBuffers',
  'miniTempWebGLIntBuffers',
  'GL',
  'AL',
  'GLUT',
  'EGL',
  'GLEW',
  'IDBStore',
  'runAndAbortIfError',
  'Asyncify',
  'Fibers',
  'SDL',
  'SDL_gfx',
  'print',
  'printErr',
  'jstoi_s',
  'WebGPU',
  'emwgpuStringToInt_BufferMapState',
  'emwgpuStringToInt_CompilationMessageType',
  'emwgpuStringToInt_DeviceLostReason',
  'emwgpuStringToInt_FeatureName',
  'emwgpuStringToInt_PreferredFormat',
];
unexportedSymbols.forEach(unexportedRuntimeSymbol);

  // End runtime exports
  // Begin JS library exports
  // End JS library exports

// end include: postlibrary.js

function checkIncomingModuleAPI() {
  ignoredModuleProp('ENVIRONMENT');
  ignoredModuleProp('arguments');
  ignoredModuleProp('canvas');
  ignoredModuleProp('dynamicLibraries');
  ignoredModuleProp('elementPointerLock');
  ignoredModuleProp('monitorRunDependencies');
  ignoredModuleProp('noExitRuntime');
  ignoredModuleProp('noInitialRun');
  ignoredModuleProp('onExit');
  ignoredModuleProp('onRuntimeInitialized');
  ignoredModuleProp('postRun');
  ignoredModuleProp('preInit');
  ignoredModuleProp('preRun');
  ignoredModuleProp('setStatus');
  ignoredModuleProp('statusMessage');
  ignoredModuleProp('stderr');
  ignoredModuleProp('stdin');
  ignoredModuleProp('stdout');
  ignoredModuleProp('thisProgram');
  ignoredModuleProp('wasm');
  ignoredModuleProp('websocket');
  ignoredModuleProp('fetchSettings');
  ignoredModuleProp('logReadFiles');
  ignoredModuleProp('loadSplitModule');
  ignoredModuleProp('onMalloc');
  ignoredModuleProp('onRealloc');
  ignoredModuleProp('onFree');
  ignoredModuleProp('onSbrkGrow');
  ignoredModuleProp('onCOSCacheHit');
  ignoredModuleProp('onCOSCacheMiss');
  ignoredModuleProp('onCOSStore');
  ignoredModuleProp('GL_MAX_TEXTURE_IMAGE_UNITS');
  ignoredModuleProp('SDL_canPlayWithWebAudio');
  ignoredModuleProp('SDL_numSimultaneouslyQueuedBuffers');
  ignoredModuleProp('freePreloadedMediaOnUse');
  ignoredModuleProp('preinitializedWebGLContext');
  ignoredModuleProp('keyboardListeningElement');
  ignoredModuleProp('doNotCaptureKeyboard');
  ignoredModuleProp('extraStackTrace');
  ignoredModuleProp('preloadPlugins');
  ignoredModuleProp('preMainLoop');
  ignoredModuleProp('postMainLoop');
  ignoredModuleProp('forcedAspectRatio');
  ignoredModuleProp('mainScriptUrlOrBlob');
  ignoredModuleProp('onFullScreen');
  ignoredModuleProp('INITIAL_MEMORY');
  ignoredModuleProp('wasmMemory');
}

// Imports from the Wasm binary.
var _bicore_adetail_image = Module['_bicore_adetail_image'] = makeInvalidEarlyAccess('_bicore_adetail_image');
var _bicore_ggml_backend_graph_copy = Module['_bicore_ggml_backend_graph_copy'] = makeInvalidEarlyAccess('_bicore_ggml_backend_graph_copy');
var _bicore_ggml_backend_graph_copy_free = Module['_bicore_ggml_backend_graph_copy_free'] = makeInvalidEarlyAccess('_bicore_ggml_backend_graph_copy_free');
var _bicore_ggml_bf16_to_fp32 = Module['_bicore_ggml_bf16_to_fp32'] = makeInvalidEarlyAccess('_bicore_ggml_bf16_to_fp32');
var _bicore_ggml_fp32_to_bf16 = Module['_bicore_ggml_fp32_to_bf16'] = makeInvalidEarlyAccess('_bicore_ggml_fp32_to_bf16');
var _bicore_ggml_graph_plan = Module['_bicore_ggml_graph_plan'] = makeInvalidEarlyAccess('_bicore_ggml_graph_plan');
var _bicore_ggml_init = Module['_bicore_ggml_init'] = makeInvalidEarlyAccess('_bicore_ggml_init');
var _bicore_ggml_tallocr_new = Module['_bicore_ggml_tallocr_new'] = makeInvalidEarlyAccess('_bicore_ggml_tallocr_new');
var _bicore_ggml_threadpool_params_default = Module['_bicore_ggml_threadpool_params_default'] = makeInvalidEarlyAccess('_bicore_ggml_threadpool_params_default');
var _bicore_gguf_init_from_buffer = Module['_bicore_gguf_init_from_buffer'] = makeInvalidEarlyAccess('_bicore_gguf_init_from_buffer');
var _bicore_gguf_init_from_callback = Module['_bicore_gguf_init_from_callback'] = makeInvalidEarlyAccess('_bicore_gguf_init_from_callback');
var _bicore_gguf_init_from_file = Module['_bicore_gguf_init_from_file'] = makeInvalidEarlyAccess('_bicore_gguf_init_from_file');
var _bicore_preprocess_canny = Module['_bicore_preprocess_canny'] = makeInvalidEarlyAccess('_bicore_preprocess_canny');
var _bicore_sd_get_preview_info = Module['_bicore_sd_get_preview_info'] = makeInvalidEarlyAccess('_bicore_sd_get_preview_info');
var _bicore_upscale = Module['_bicore_upscale'] = makeInvalidEarlyAccess('_bicore_upscale');
var _bicore_abi_version = Module['_bicore_abi_version'] = makeInvalidEarlyAccess('_bicore_abi_version');
var _bicore_pointer_bytes = Module['_bicore_pointer_bytes'] = makeInvalidEarlyAccess('_bicore_pointer_bytes');
var _bicore_schema_hash = Module['_bicore_schema_hash'] = makeInvalidEarlyAccess('_bicore_schema_hash');
var _bicore_model_io_capabilities = Module['_bicore_model_io_capabilities'] = makeInvalidEarlyAccess('_bicore_model_io_capabilities');
var _sdc_test_gguf_offset = Module['_sdc_test_gguf_offset'] = makeInvalidEarlyAccess('_sdc_test_gguf_offset');
var _sdc_test_gguf_value = Module['_sdc_test_gguf_value'] = makeInvalidEarlyAccess('_sdc_test_gguf_value');
var _sdc_test_callbacks = Module['_sdc_test_callbacks'] = makeInvalidEarlyAccess('_sdc_test_callbacks');
var _sdc_test_safetensors_offset = Module['_sdc_test_safetensors_offset'] = makeInvalidEarlyAccess('_sdc_test_safetensors_offset');
var _sdc_test_safetensors_value = Module['_sdc_test_safetensors_value'] = makeInvalidEarlyAccess('_sdc_test_safetensors_value');
var _sdc_test_model_tensor_count = Module['_sdc_test_model_tensor_count'] = makeInvalidEarlyAccess('_sdc_test_model_tensor_count');
var _sdc_test_gguf_shape = Module['_sdc_test_gguf_shape'] = makeInvalidEarlyAccess('_sdc_test_gguf_shape');
var _sdc_test_gguf_original_shape_values = Module['_sdc_test_gguf_original_shape_values'] = makeInvalidEarlyAccess('_sdc_test_gguf_original_shape_values');
var _ggml_new_tensor_2d = Module['_ggml_new_tensor_2d'] = makeInvalidEarlyAccess('_ggml_new_tensor_2d');
var _ggml_new_tensor_1d = Module['_ggml_new_tensor_1d'] = makeInvalidEarlyAccess('_ggml_new_tensor_1d');
var _ggml_set_f32 = Module['_ggml_set_f32'] = makeInvalidEarlyAccess('_ggml_set_f32');
var _ggml_mul_mat = Module['_ggml_mul_mat'] = makeInvalidEarlyAccess('_ggml_mul_mat');
var _ggml_new_graph = Module['_ggml_new_graph'] = makeInvalidEarlyAccess('_ggml_new_graph');
var _ggml_build_forward_expand = Module['_ggml_build_forward_expand'] = makeInvalidEarlyAccess('_ggml_build_forward_expand');
var _ggml_graph_compute_with_ctx = Module['_ggml_graph_compute_with_ctx'] = makeInvalidEarlyAccess('_ggml_graph_compute_with_ctx');
var _ggml_free = Module['_ggml_free'] = makeInvalidEarlyAccess('_ggml_free');
var _sdc_test_qwen_timestep = Module['_sdc_test_qwen_timestep'] = makeInvalidEarlyAccess('_sdc_test_qwen_timestep');
var _ggml_backend_cpu_init = Module['_ggml_backend_cpu_init'] = makeInvalidEarlyAccess('_ggml_backend_cpu_init');
var _ggml_backend_init_by_name = Module['_ggml_backend_init_by_name'] = makeInvalidEarlyAccess('_ggml_backend_init_by_name');
var _ggml_backend_free = Module['_ggml_backend_free'] = makeInvalidEarlyAccess('_ggml_backend_free');
var _ggml_backend_is_cpu = Module['_ggml_backend_is_cpu'] = makeInvalidEarlyAccess('_ggml_backend_is_cpu');
var _ggml_backend_cpu_set_n_threads = Module['_ggml_backend_cpu_set_n_threads'] = makeInvalidEarlyAccess('_ggml_backend_cpu_set_n_threads');
var _ggml_backend_alloc_ctx_tensors = Module['_ggml_backend_alloc_ctx_tensors'] = makeInvalidEarlyAccess('_ggml_backend_alloc_ctx_tensors');
var _ggml_backend_buffer_set_usage = Module['_ggml_backend_buffer_set_usage'] = makeInvalidEarlyAccess('_ggml_backend_buffer_set_usage');
var _ggml_view_2d = Module['_ggml_view_2d'] = makeInvalidEarlyAccess('_ggml_view_2d');
var _ggml_get_rows = Module['_ggml_get_rows'] = makeInvalidEarlyAccess('_ggml_get_rows');
var _ggml_add = Module['_ggml_add'] = makeInvalidEarlyAccess('_ggml_add');
var _ggml_new_graph_custom = Module['_ggml_new_graph_custom'] = makeInvalidEarlyAccess('_ggml_new_graph_custom');
var _ggml_backend_supports_op = Module['_ggml_backend_supports_op'] = makeInvalidEarlyAccess('_ggml_backend_supports_op');
var _ggml_backend_buffer_free = Module['_ggml_backend_buffer_free'] = makeInvalidEarlyAccess('_ggml_backend_buffer_free');
var _ggml_backend_tensor_set = Module['_ggml_backend_tensor_set'] = makeInvalidEarlyAccess('_ggml_backend_tensor_set');
var _ggml_set_input = Module['_ggml_set_input'] = makeInvalidEarlyAccess('_ggml_set_input');
var _ggml_set_output = Module['_ggml_set_output'] = makeInvalidEarlyAccess('_ggml_set_output');
var _ggml_graph_n_nodes = Module['_ggml_graph_n_nodes'] = makeInvalidEarlyAccess('_ggml_graph_n_nodes');
var _ggml_graph_node = Module['_ggml_graph_node'] = makeInvalidEarlyAccess('_ggml_graph_node');
var _ggml_get_unary_op = Module['_ggml_get_unary_op'] = makeInvalidEarlyAccess('_ggml_get_unary_op');
var _ggml_backend_sched_get_tensor_backend = Module['_ggml_backend_sched_get_tensor_backend'] = makeInvalidEarlyAccess('_ggml_backend_sched_get_tensor_backend');
var _ggml_backend_buffer_get_type = Module['_ggml_backend_buffer_get_type'] = makeInvalidEarlyAccess('_ggml_backend_buffer_get_type');
var _ggml_backend_supports_buft = Module['_ggml_backend_supports_buft'] = makeInvalidEarlyAccess('_ggml_backend_supports_buft');
var _ggml_backend_sched_graph_compute = Module['_ggml_backend_sched_graph_compute'] = makeInvalidEarlyAccess('_ggml_backend_sched_graph_compute');
var _ggml_backend_graph_compute = Module['_ggml_backend_graph_compute'] = makeInvalidEarlyAccess('_ggml_backend_graph_compute');
var _ggml_backend_tensor_get = Module['_ggml_backend_tensor_get'] = makeInvalidEarlyAccess('_ggml_backend_tensor_get');
var _ggml_fp32_to_fp16 = Module['_ggml_fp32_to_fp16'] = makeInvalidEarlyAccess('_ggml_fp32_to_fp16');
var _ggml_set_name = Module['_ggml_set_name'] = makeInvalidEarlyAccess('_ggml_set_name');
var _ggml_silu = Module['_ggml_silu'] = makeInvalidEarlyAccess('_ggml_silu');
var _ggml_backend_buffer_get_size = Module['_ggml_backend_buffer_get_size'] = makeInvalidEarlyAccess('_ggml_backend_buffer_get_size');
var _ggml_backend_buffer_get_usage = Module['_ggml_backend_buffer_get_usage'] = makeInvalidEarlyAccess('_ggml_backend_buffer_get_usage');
var _ggml_backend_sched_set_tensor_backend = Module['_ggml_backend_sched_set_tensor_backend'] = makeInvalidEarlyAccess('_ggml_backend_sched_set_tensor_backend');
var _ggml_blck_size = Module['_ggml_blck_size'] = makeInvalidEarlyAccess('_ggml_blck_size');
var _ggml_mul = Module['_ggml_mul'] = makeInvalidEarlyAccess('_ggml_mul');
var _ggml_add_inplace = Module['_ggml_add_inplace'] = makeInvalidEarlyAccess('_ggml_add_inplace');
var _sdc_test_bf16_weights = Module['_sdc_test_bf16_weights'] = makeInvalidEarlyAccess('_sdc_test_bf16_weights');
var _sd_ctx_params_init = Module['_sd_ctx_params_init'] = makeInvalidEarlyAccess('_sd_ctx_params_init');
var _ggml_nbytes = Module['_ggml_nbytes'] = makeInvalidEarlyAccess('_ggml_nbytes');
var _ggml_fp32_to_bf16_row = Module['_ggml_fp32_to_bf16_row'] = makeInvalidEarlyAccess('_ggml_fp32_to_bf16_row');
var _gguf_init_empty = Module['_gguf_init_empty'] = makeInvalidEarlyAccess('_gguf_init_empty');
var _gguf_add_tensor = Module['_gguf_add_tensor'] = makeInvalidEarlyAccess('_gguf_add_tensor');
var _gguf_write_to_file = Module['_gguf_write_to_file'] = makeInvalidEarlyAccess('_gguf_write_to_file');
var _gguf_free = Module['_gguf_free'] = makeInvalidEarlyAccess('_gguf_free');
var _ggml_type_size = Module['_ggml_type_size'] = makeInvalidEarlyAccess('_ggml_type_size');
var _ggml_row_size = Module['_ggml_row_size'] = makeInvalidEarlyAccess('_ggml_row_size');
var _ggml_is_contiguous = Module['_ggml_is_contiguous'] = makeInvalidEarlyAccess('_ggml_is_contiguous');
var _ggml_backend_get_device = Module['_ggml_backend_get_device'] = makeInvalidEarlyAccess('_ggml_backend_get_device');
var _ggml_backend_dev_type = Module['_ggml_backend_dev_type'] = makeInvalidEarlyAccess('_ggml_backend_dev_type');
var _ggml_backend_buffer_is_host = Module['_ggml_backend_buffer_is_host'] = makeInvalidEarlyAccess('_ggml_backend_buffer_is_host');
var _ggml_get_tensor = Module['_ggml_get_tensor'] = makeInvalidEarlyAccess('_ggml_get_tensor');
var _ggml_new_tensor = Module['_ggml_new_tensor'] = makeInvalidEarlyAccess('_ggml_new_tensor');
var _ggml_nelements = Module['_ggml_nelements'] = makeInvalidEarlyAccess('_ggml_nelements');
var _ggml_view_3d = Module['_ggml_view_3d'] = makeInvalidEarlyAccess('_ggml_view_3d');
var _ggml_new_tensor_3d = Module['_ggml_new_tensor_3d'] = makeInvalidEarlyAccess('_ggml_new_tensor_3d');
var _ggml_mul_mat_id = Module['_ggml_mul_mat_id'] = makeInvalidEarlyAccess('_ggml_mul_mat_id');
var _ggml_backend_synchronize = Module['_ggml_backend_synchronize'] = makeInvalidEarlyAccess('_ggml_backend_synchronize');
var _sdc_test_graph_walk = Module['_sdc_test_graph_walk'] = makeInvalidEarlyAccess('_sdc_test_graph_walk');
var _ggml_scale = Module['_ggml_scale'] = makeInvalidEarlyAccess('_ggml_scale');
var _ggml_build_forward_select = Module['_ggml_build_forward_select'] = makeInvalidEarlyAccess('_ggml_build_forward_select');
var _ggml_set_param = Module['_ggml_set_param'] = makeInvalidEarlyAccess('_ggml_set_param');
var _ggml_tensor_overhead = Module['_ggml_tensor_overhead'] = makeInvalidEarlyAccess('_ggml_tensor_overhead');
var _ggml_graph_overhead_custom = Module['_ggml_graph_overhead_custom'] = makeInvalidEarlyAccess('_ggml_graph_overhead_custom');
var _sdc_test_conv3d_bias = Module['_sdc_test_conv3d_bias'] = makeInvalidEarlyAccess('_sdc_test_conv3d_bias');
var _ggml_new_tensor_4d = Module['_ggml_new_tensor_4d'] = makeInvalidEarlyAccess('_ggml_new_tensor_4d');
var _sdc_test_webgpu_performance = Module['_sdc_test_webgpu_performance'] = makeInvalidEarlyAccess('_sdc_test_webgpu_performance');
var _ggml_reshape_1d = Module['_ggml_reshape_1d'] = makeInvalidEarlyAccess('_ggml_reshape_1d');
var _ggml_concat = Module['_ggml_concat'] = makeInvalidEarlyAccess('_ggml_concat');
var _ggml_scale_bias = Module['_ggml_scale_bias'] = makeInvalidEarlyAccess('_ggml_scale_bias');
var _ggml_set_inplace = Module['_ggml_set_inplace'] = makeInvalidEarlyAccess('_ggml_set_inplace');
var _ggml_soft_max_ext_inplace = Module['_ggml_soft_max_ext_inplace'] = makeInvalidEarlyAccess('_ggml_soft_max_ext_inplace');
var _ggml_soft_max_ext = Module['_ggml_soft_max_ext'] = makeInvalidEarlyAccess('_ggml_soft_max_ext');
var _ggml_soft_max_add_sinks = Module['_ggml_soft_max_add_sinks'] = makeInvalidEarlyAccess('_ggml_soft_max_add_sinks');
var _ggml_permute = Module['_ggml_permute'] = makeInvalidEarlyAccess('_ggml_permute');
var _ggml_cont = Module['_ggml_cont'] = makeInvalidEarlyAccess('_ggml_cont');
var _ggml_norm_inplace = Module['_ggml_norm_inplace'] = makeInvalidEarlyAccess('_ggml_norm_inplace');
var _ggml_norm = Module['_ggml_norm'] = makeInvalidEarlyAccess('_ggml_norm');
var _ggml_rms_norm_inplace = Module['_ggml_rms_norm_inplace'] = makeInvalidEarlyAccess('_ggml_rms_norm_inplace');
var _ggml_rms_norm = Module['_ggml_rms_norm'] = makeInvalidEarlyAccess('_ggml_rms_norm');
var _ggml_gallocr_free = Module['_ggml_gallocr_free'] = makeInvalidEarlyAccess('_ggml_gallocr_free');
var _ggml_backend_get_default_buffer_type = Module['_ggml_backend_get_default_buffer_type'] = makeInvalidEarlyAccess('_ggml_backend_get_default_buffer_type');
var _ggml_gallocr_new = Module['_ggml_gallocr_new'] = makeInvalidEarlyAccess('_ggml_gallocr_new');
var _ggml_gallocr_alloc_graph = Module['_ggml_gallocr_alloc_graph'] = makeInvalidEarlyAccess('_ggml_gallocr_alloc_graph');
var _ggml_tanh = Module['_ggml_tanh'] = makeInvalidEarlyAccess('_ggml_tanh');
var _ggml_is_contiguous_1 = Module['_ggml_is_contiguous_1'] = makeInvalidEarlyAccess('_ggml_is_contiguous_1');
var _ggml_are_same_shape = Module['_ggml_are_same_shape'] = makeInvalidEarlyAccess('_ggml_are_same_shape');
var _ggml_swiglu_split = Module['_ggml_swiglu_split'] = makeInvalidEarlyAccess('_ggml_swiglu_split');
var _ggml_swiglu = Module['_ggml_swiglu'] = makeInvalidEarlyAccess('_ggml_swiglu');
var _ggml_backend_dev_backend_reg = Module['_ggml_backend_dev_backend_reg'] = makeInvalidEarlyAccess('_ggml_backend_dev_backend_reg');
var _ggml_backend_reg_dev_count = Module['_ggml_backend_reg_dev_count'] = makeInvalidEarlyAccess('_ggml_backend_reg_dev_count');
var _ggml_backend_reg_dev_get = Module['_ggml_backend_reg_dev_get'] = makeInvalidEarlyAccess('_ggml_backend_reg_dev_get');
var _ggml_reshape_4d = Module['_ggml_reshape_4d'] = makeInvalidEarlyAccess('_ggml_reshape_4d');
var _ggml_repeat = Module['_ggml_repeat'] = makeInvalidEarlyAccess('_ggml_repeat');
var _ggml_reshape_3d = Module['_ggml_reshape_3d'] = makeInvalidEarlyAccess('_ggml_reshape_3d');
var _convert_with_components = Module['_convert_with_components'] = makeInvalidEarlyAccess('_convert_with_components');
var _convert = Module['_convert'] = makeInvalidEarlyAccess('_convert');
var _ggml_backend_sched_free = Module['_ggml_backend_sched_free'] = makeInvalidEarlyAccess('_ggml_backend_sched_free');
var _ggml_backend_sched_synchronize = Module['_ggml_backend_sched_synchronize'] = makeInvalidEarlyAccess('_ggml_backend_sched_synchronize');
var _ggml_backend_name = Module['_ggml_backend_name'] = makeInvalidEarlyAccess('_ggml_backend_name');
var _ggml_backend_sched_new = Module['_ggml_backend_sched_new'] = makeInvalidEarlyAccess('_ggml_backend_sched_new');
var _ggml_backend_dev_host_buffer_type = Module['_ggml_backend_dev_host_buffer_type'] = makeInvalidEarlyAccess('_ggml_backend_dev_host_buffer_type');
var _ggml_backend_sched_get_buffer_size = Module['_ggml_backend_sched_get_buffer_size'] = makeInvalidEarlyAccess('_ggml_backend_sched_get_buffer_size');
var _ggml_backend_reg_name = Module['_ggml_backend_reg_name'] = makeInvalidEarlyAccess('_ggml_backend_reg_name');
var _ggml_backend_buft_get_device = Module['_ggml_backend_buft_get_device'] = makeInvalidEarlyAccess('_ggml_backend_buft_get_device');
var _ggml_backend_sched_reset = Module['_ggml_backend_sched_reset'] = makeInvalidEarlyAccess('_ggml_backend_sched_reset');
var _ggml_backend_sched_alloc_graph = Module['_ggml_backend_sched_alloc_graph'] = makeInvalidEarlyAccess('_ggml_backend_sched_alloc_graph');
var _ggml_get_glu_op = Module['_ggml_get_glu_op'] = makeInvalidEarlyAccess('_ggml_get_glu_op');
var _ggml_backend_sched_reserve_size = Module['_ggml_backend_sched_reserve_size'] = makeInvalidEarlyAccess('_ggml_backend_sched_reserve_size');
var _ggml_backend_alloc_buffer = Module['_ggml_backend_alloc_buffer'] = makeInvalidEarlyAccess('_ggml_backend_alloc_buffer');
var _ggml_dup_tensor = Module['_ggml_dup_tensor'] = makeInvalidEarlyAccess('_ggml_dup_tensor');
var _ggml_op_name = Module['_ggml_op_name'] = makeInvalidEarlyAccess('_ggml_op_name');
var _ggml_graph_clear = Module['_ggml_graph_clear'] = makeInvalidEarlyAccess('_ggml_graph_clear');
var _ggml_graph_add_node = Module['_ggml_graph_add_node'] = makeInvalidEarlyAccess('_ggml_graph_add_node');
var _ggml_backend_graph_compute_async = Module['_ggml_backend_graph_compute_async'] = makeInvalidEarlyAccess('_ggml_backend_graph_compute_async');
var _ggml_backend_dev_buffer_from_host_ptr = Module['_ggml_backend_dev_buffer_from_host_ptr'] = makeInvalidEarlyAccess('_ggml_backend_dev_buffer_from_host_ptr');
var _ggml_view_4d = Module['_ggml_view_4d'] = makeInvalidEarlyAccess('_ggml_view_4d');
var _ggml_swiglu_swapped = Module['_ggml_swiglu_swapped'] = makeInvalidEarlyAccess('_ggml_swiglu_swapped');
var _ggml_sigmoid = Module['_ggml_sigmoid'] = makeInvalidEarlyAccess('_ggml_sigmoid');
var _ggml_scale_inplace = Module['_ggml_scale_inplace'] = makeInvalidEarlyAccess('_ggml_scale_inplace');
var _ggml_gelu_inplace = Module['_ggml_gelu_inplace'] = makeInvalidEarlyAccess('_ggml_gelu_inplace');
var _ggml_gelu = Module['_ggml_gelu'] = makeInvalidEarlyAccess('_ggml_gelu');
var _ggml_gelu_quick_inplace = Module['_ggml_gelu_quick_inplace'] = makeInvalidEarlyAccess('_ggml_gelu_quick_inplace');
var _ggml_gelu_quick = Module['_ggml_gelu_quick'] = makeInvalidEarlyAccess('_ggml_gelu_quick');
var _ggml_reshape_2d = Module['_ggml_reshape_2d'] = makeInvalidEarlyAccess('_ggml_reshape_2d');
var _ggml_prec_set_acc = Module['_ggml_prec_set_acc'] = makeInvalidEarlyAccess('_ggml_prec_set_acc');
var _ggml_pad_ext_circular = Module['_ggml_pad_ext_circular'] = makeInvalidEarlyAccess('_ggml_pad_ext_circular');
var _ggml_pad_ext = Module['_ggml_pad_ext'] = makeInvalidEarlyAccess('_ggml_pad_ext');
var _ggml_roll = Module['_ggml_roll'] = makeInvalidEarlyAccess('_ggml_roll');
var _ggml_is_vector = Module['_ggml_is_vector'] = makeInvalidEarlyAccess('_ggml_is_vector');
var _ggml_cast = Module['_ggml_cast'] = makeInvalidEarlyAccess('_ggml_cast');
var _ggml_conv_1d = Module['_ggml_conv_1d'] = makeInvalidEarlyAccess('_ggml_conv_1d');
var _ggml_im2col = Module['_ggml_im2col'] = makeInvalidEarlyAccess('_ggml_im2col');
var _ggml_n_dims = Module['_ggml_n_dims'] = makeInvalidEarlyAccess('_ggml_n_dims');
var _ggml_conv_2d_direct = Module['_ggml_conv_2d_direct'] = makeInvalidEarlyAccess('_ggml_conv_2d_direct');
var _ggml_conv_2d = Module['_ggml_conv_2d'] = makeInvalidEarlyAccess('_ggml_conv_2d');
var _ggml_conv_3d_direct = Module['_ggml_conv_3d_direct'] = makeInvalidEarlyAccess('_ggml_conv_3d_direct');
var _ggml_im2col_3d = Module['_ggml_im2col_3d'] = makeInvalidEarlyAccess('_ggml_im2col_3d');
var _ggml_conv_3d = Module['_ggml_conv_3d'] = makeInvalidEarlyAccess('_ggml_conv_3d');
var _ggml_repeat_4d = Module['_ggml_repeat_4d'] = makeInvalidEarlyAccess('_ggml_repeat_4d');
var _ggml_is_transposed = Module['_ggml_is_transposed'] = makeInvalidEarlyAccess('_ggml_is_transposed');
var _ggml_reshape = Module['_ggml_reshape'] = makeInvalidEarlyAccess('_ggml_reshape');
var _ggml_pad = Module['_ggml_pad'] = makeInvalidEarlyAccess('_ggml_pad');
var _ggml_flash_attn_ext = Module['_ggml_flash_attn_ext'] = makeInvalidEarlyAccess('_ggml_flash_attn_ext');
var _ggml_flash_attn_ext_add_sinks = Module['_ggml_flash_attn_ext_add_sinks'] = makeInvalidEarlyAccess('_ggml_flash_attn_ext_add_sinks');
var _ggml_soft_max = Module['_ggml_soft_max'] = makeInvalidEarlyAccess('_ggml_soft_max');
var _ggml_soft_max_inplace = Module['_ggml_soft_max_inplace'] = makeInvalidEarlyAccess('_ggml_soft_max_inplace');
var _ggml_mul_inplace = Module['_ggml_mul_inplace'] = makeInvalidEarlyAccess('_ggml_mul_inplace');
var _ggml_group_norm = Module['_ggml_group_norm'] = makeInvalidEarlyAccess('_ggml_group_norm');
var _ggml_timestep_embedding = Module['_ggml_timestep_embedding'] = makeInvalidEarlyAccess('_ggml_timestep_embedding');
var _ggml_sub = Module['_ggml_sub'] = makeInvalidEarlyAccess('_ggml_sub');
var _ggml_custom_4d = Module['_ggml_custom_4d'] = makeInvalidEarlyAccess('_ggml_custom_4d');
var _ggml_conv_2d_dw_direct = Module['_ggml_conv_2d_dw_direct'] = makeInvalidEarlyAccess('_ggml_conv_2d_dw_direct');
var _ggml_conv_2d_dw = Module['_ggml_conv_2d_dw'] = makeInvalidEarlyAccess('_ggml_conv_2d_dw');
var _ggml_view_1d = Module['_ggml_view_1d'] = makeInvalidEarlyAccess('_ggml_view_1d');
var _sd_add_rpc_servers = Module['_sd_add_rpc_servers'] = makeInvalidEarlyAccess('_sd_add_rpc_servers');
var _ggml_unravel_index = Module['_ggml_unravel_index'] = makeInvalidEarlyAccess('_ggml_unravel_index');
var _ggml_backend_reg_by_name = Module['_ggml_backend_reg_by_name'] = makeInvalidEarlyAccess('_ggml_backend_reg_by_name');
var _ggml_backend_load_all = Module['_ggml_backend_load_all'] = makeInvalidEarlyAccess('_ggml_backend_load_all');
var _ggml_backend_reg_get_proc_address = Module['_ggml_backend_reg_get_proc_address'] = makeInvalidEarlyAccess('_ggml_backend_reg_get_proc_address');
var _ggml_backend_register = Module['_ggml_backend_register'] = makeInvalidEarlyAccess('_ggml_backend_register');
var _ggml_backend_dev_name = Module['_ggml_backend_dev_name'] = makeInvalidEarlyAccess('_ggml_backend_dev_name');
var _ggml_backend_dev_count = Module['_ggml_backend_dev_count'] = makeInvalidEarlyAccess('_ggml_backend_dev_count');
var _ggml_backend_dev_get = Module['_ggml_backend_dev_get'] = makeInvalidEarlyAccess('_ggml_backend_dev_get');
var _ggml_backend_dev_by_type = Module['_ggml_backend_dev_by_type'] = makeInvalidEarlyAccess('_ggml_backend_dev_by_type');
var _ggml_backend_init_by_type = Module['_ggml_backend_init_by_type'] = makeInvalidEarlyAccess('_ggml_backend_init_by_type');
var _sd_get_system_info = Module['_sd_get_system_info'] = makeInvalidEarlyAccess('_sd_get_system_info');
var _ggml_backend_dev_get_props = Module['_ggml_backend_dev_get_props'] = makeInvalidEarlyAccess('_ggml_backend_dev_get_props');
var _ggml_backend_init_best = Module['_ggml_backend_init_best'] = makeInvalidEarlyAccess('_ggml_backend_init_best');
var _ggml_backend_dev_init = Module['_ggml_backend_dev_init'] = makeInvalidEarlyAccess('_ggml_backend_dev_init');
var _ggml_backend_tensor_get_async = Module['_ggml_backend_tensor_get_async'] = makeInvalidEarlyAccess('_ggml_backend_tensor_get_async');
var _ggml_fp16_to_fp32 = Module['_ggml_fp16_to_fp32'] = makeInvalidEarlyAccess('_ggml_fp16_to_fp32');
var _ggml_backend_dev_memory = Module['_ggml_backend_dev_memory'] = makeInvalidEarlyAccess('_ggml_backend_dev_memory');
var _ggml_gallocr_reserve_n_size = Module['_ggml_gallocr_reserve_n_size'] = makeInvalidEarlyAccess('_ggml_gallocr_reserve_n_size');
var _ggml_time_ms = Module['_ggml_time_ms'] = makeInvalidEarlyAccess('_ggml_time_ms');
var _ggml_backend_tensor_copy_async = Module['_ggml_backend_tensor_copy_async'] = makeInvalidEarlyAccess('_ggml_backend_tensor_copy_async');
var _ggml_backend_tensor_copy = Module['_ggml_backend_tensor_copy'] = makeInvalidEarlyAccess('_ggml_backend_tensor_copy');
var _ggml_backend_buft_get_alloc_size = Module['_ggml_backend_buft_get_alloc_size'] = makeInvalidEarlyAccess('_ggml_backend_buft_get_alloc_size');
var _ggml_backend_buft_get_alignment = Module['_ggml_backend_buft_get_alignment'] = makeInvalidEarlyAccess('_ggml_backend_buft_get_alignment');
var _sd_get_num_physical_cores = Module['_sd_get_num_physical_cores'] = makeInvalidEarlyAccess('_sd_get_num_physical_cores');
var _sd_type_name = Module['_sd_type_name'] = makeInvalidEarlyAccess('_sd_type_name');
var _fflush = makeInvalidEarlyAccess('_fflush');
var _sd_set_graph_diagnostics = Module['_sd_set_graph_diagnostics'] = makeInvalidEarlyAccess('_sd_set_graph_diagnostics');
var _sd_set_log_callback = Module['_sd_set_log_callback'] = makeInvalidEarlyAccess('_sd_set_log_callback');
var _sd_set_progress_callback = Module['_sd_set_progress_callback'] = makeInvalidEarlyAccess('_sd_set_progress_callback');
var _sd_set_preview_callback = Module['_sd_set_preview_callback'] = makeInvalidEarlyAccess('_sd_set_preview_callback');
var _sd_set_backend_eval_callback = Module['_sd_set_backend_eval_callback'] = makeInvalidEarlyAccess('_sd_set_backend_eval_callback');
var _malloc = Module['_malloc'] = makeInvalidEarlyAccess('_malloc');
var _free = Module['_free'] = makeInvalidEarlyAccess('_free');
var _sd_list_devices = Module['_sd_list_devices'] = makeInvalidEarlyAccess('_sd_list_devices');
var _ggml_backend_dev_description = Module['_ggml_backend_dev_description'] = makeInvalidEarlyAccess('_ggml_backend_dev_description');
var _new_adetailer_ctx = Module['_new_adetailer_ctx'] = makeInvalidEarlyAccess('_new_adetailer_ctx');
var _free_adetailer_ctx = Module['_free_adetailer_ctx'] = makeInvalidEarlyAccess('_free_adetailer_ctx');
var _ggml_graph_overhead = Module['_ggml_graph_overhead'] = makeInvalidEarlyAccess('_ggml_graph_overhead');
var _ggml_get_first_tensor = Module['_ggml_get_first_tensor'] = makeInvalidEarlyAccess('_ggml_get_first_tensor');
var _ggml_get_next_tensor = Module['_ggml_get_next_tensor'] = makeInvalidEarlyAccess('_ggml_get_next_tensor');
var _ggml_backend_buft_get_max_size = Module['_ggml_backend_buft_get_max_size'] = makeInvalidEarlyAccess('_ggml_backend_buft_get_max_size');
var _ggml_type_name = Module['_ggml_type_name'] = makeInvalidEarlyAccess('_ggml_type_name');
var _ggml_get_name = Module['_ggml_get_name'] = makeInvalidEarlyAccess('_ggml_get_name');
var _ggml_backend_sched_set_eval_callback = Module['_ggml_backend_sched_set_eval_callback'] = makeInvalidEarlyAccess('_ggml_backend_sched_set_eval_callback');
var _ggml_backend_sched_graph_compute_async = Module['_ggml_backend_sched_graph_compute_async'] = makeInvalidEarlyAccess('_ggml_backend_sched_graph_compute_async');
var _ggml_status_to_string = Module['_ggml_status_to_string'] = makeInvalidEarlyAccess('_ggml_status_to_string');
var _str_to_sample_method = Module['_str_to_sample_method'] = makeInvalidEarlyAccess('_str_to_sample_method');
var _str_to_scheduler = Module['_str_to_scheduler'] = makeInvalidEarlyAccess('_str_to_scheduler');
var _generate_image = Module['_generate_image'] = makeInvalidEarlyAccess('_generate_image');
var _free_sd_image_generation_result = Module['_free_sd_image_generation_result'] = makeInvalidEarlyAccess('_free_sd_image_generation_result');
var _ggml_upscale = Module['_ggml_upscale'] = makeInvalidEarlyAccess('_ggml_upscale');
var _ggml_silu_inplace = Module['_ggml_silu_inplace'] = makeInvalidEarlyAccess('_ggml_silu_inplace');
var _ggml_pool_2d = Module['_ggml_pool_2d'] = makeInvalidEarlyAccess('_ggml_pool_2d');
var _sd_control_type_name = Module['_sd_control_type_name'] = makeInvalidEarlyAccess('_sd_control_type_name');
var _sd_sample_method_name = Module['_sd_sample_method_name'] = makeInvalidEarlyAccess('_sd_sample_method_name');
var _sd_scheduler_name = Module['_sd_scheduler_name'] = makeInvalidEarlyAccess('_sd_scheduler_name');
var _sd_img_gen_params_init = Module['_sd_img_gen_params_init'] = makeInvalidEarlyAccess('_sd_img_gen_params_init');
var _free_sd_images = Module['_free_sd_images'] = makeInvalidEarlyAccess('_free_sd_images');
var _free_sd_video_generation_result = Module['_free_sd_video_generation_result'] = makeInvalidEarlyAccess('_free_sd_video_generation_result');
var _free_sd_audio = Module['_free_sd_audio'] = makeInvalidEarlyAccess('_free_sd_audio');
var _sd_hires_upscaler_name = Module['_sd_hires_upscaler_name'] = makeInvalidEarlyAccess('_sd_hires_upscaler_name');
var _ggml_get_type_traits = Module['_ggml_get_type_traits'] = makeInvalidEarlyAccess('_ggml_get_type_traits');
var _gguf_write_to_file_ptr = Module['_gguf_write_to_file_ptr'] = makeInvalidEarlyAccess('_gguf_write_to_file_ptr');
var _gguf_get_meta_size = Module['_gguf_get_meta_size'] = makeInvalidEarlyAccess('_gguf_get_meta_size');
var _gguf_get_tensor_offset = Module['_gguf_get_tensor_offset'] = makeInvalidEarlyAccess('_gguf_get_tensor_offset');
var _ggml_fp32_to_fp16_row = Module['_ggml_fp32_to_fp16_row'] = makeInvalidEarlyAccess('_ggml_fp32_to_fp16_row');
var _ggml_quantize_chunk = Module['_ggml_quantize_chunk'] = makeInvalidEarlyAccess('_ggml_quantize_chunk');
var _ggml_fp16_to_fp32_row = Module['_ggml_fp16_to_fp32_row'] = makeInvalidEarlyAccess('_ggml_fp16_to_fp32_row');
var _ggml_is_quantized = Module['_ggml_is_quantized'] = makeInvalidEarlyAccess('_ggml_is_quantized');
var _ggml_backend_cpu_buffer_from_ptr = Module['_ggml_backend_cpu_buffer_from_ptr'] = makeInvalidEarlyAccess('_ggml_backend_cpu_buffer_from_ptr');
var _ggml_backend_buffer_get_base = Module['_ggml_backend_buffer_get_base'] = makeInvalidEarlyAccess('_ggml_backend_buffer_get_base');
var _ggml_bf16_to_fp32_row = Module['_ggml_bf16_to_fp32_row'] = makeInvalidEarlyAccess('_ggml_bf16_to_fp32_row');
var _ggml_backend_get_alignment = Module['_ggml_backend_get_alignment'] = makeInvalidEarlyAccess('_ggml_backend_get_alignment');
var _ggml_backend_buft_alloc_buffer = Module['_ggml_backend_buft_alloc_buffer'] = makeInvalidEarlyAccess('_ggml_backend_buft_alloc_buffer');
var _ggml_backend_dev_supports_op = Module['_ggml_backend_dev_supports_op'] = makeInvalidEarlyAccess('_ggml_backend_dev_supports_op');
var _ggml_backend_buft_is_host = Module['_ggml_backend_buft_is_host'] = makeInvalidEarlyAccess('_ggml_backend_buft_is_host');
var _ggml_backend_buft_name = Module['_ggml_backend_buft_name'] = makeInvalidEarlyAccess('_ggml_backend_buft_name');
var _ggml_backend_alloc_ctx_tensors_from_buft = Module['_ggml_backend_alloc_ctx_tensors_from_buft'] = makeInvalidEarlyAccess('_ggml_backend_alloc_ctx_tensors_from_buft');
var _ggml_backend_dev_buffer_type = Module['_ggml_backend_dev_buffer_type'] = makeInvalidEarlyAccess('_ggml_backend_dev_buffer_type');
var _ggml_backend_buffer_get_alignment = Module['_ggml_backend_buffer_get_alignment'] = makeInvalidEarlyAccess('_ggml_backend_buffer_get_alignment');
var _ggml_backend_buffer_get_alloc_size = Module['_ggml_backend_buffer_get_alloc_size'] = makeInvalidEarlyAccess('_ggml_backend_buffer_get_alloc_size');
var _ggml_backend_tensor_alloc = Module['_ggml_backend_tensor_alloc'] = makeInvalidEarlyAccess('_ggml_backend_tensor_alloc');
var _ggml_cpy = Module['_ggml_cpy'] = makeInvalidEarlyAccess('_ggml_cpy');
var _ggml_transpose = Module['_ggml_transpose'] = makeInvalidEarlyAccess('_ggml_transpose');
var _ggml_interpolate = Module['_ggml_interpolate'] = makeInvalidEarlyAccess('_ggml_interpolate');
var _ggml_backend_event_synchronize = Module['_ggml_backend_event_synchronize'] = makeInvalidEarlyAccess('_ggml_backend_event_synchronize');
var _ggml_backend_event_free = Module['_ggml_backend_event_free'] = makeInvalidEarlyAccess('_ggml_backend_event_free');
var _ggml_backend_tensor_set_async = Module['_ggml_backend_tensor_set_async'] = makeInvalidEarlyAccess('_ggml_backend_tensor_set_async');
var _ggml_backend_event_new = Module['_ggml_backend_event_new'] = makeInvalidEarlyAccess('_ggml_backend_event_new');
var _ggml_backend_event_record = Module['_ggml_backend_event_record'] = makeInvalidEarlyAccess('_ggml_backend_event_record');
var _ggml_softplus = Module['_ggml_softplus'] = makeInvalidEarlyAccess('_ggml_softplus');
var _ggml_exp = Module['_ggml_exp'] = makeInvalidEarlyAccess('_ggml_exp');
var _ggml_neg = Module['_ggml_neg'] = makeInvalidEarlyAccess('_ggml_neg');
var _ggml_gated_delta_net = Module['_ggml_gated_delta_net'] = makeInvalidEarlyAccess('_ggml_gated_delta_net');
var _ggml_div = Module['_ggml_div'] = makeInvalidEarlyAccess('_ggml_div');
var _ggml_geglu_split = Module['_ggml_geglu_split'] = makeInvalidEarlyAccess('_ggml_geglu_split');
var _ggml_gelu_erf = Module['_ggml_gelu_erf'] = makeInvalidEarlyAccess('_ggml_gelu_erf');
var _ggml_rope_ext = Module['_ggml_rope_ext'] = makeInvalidEarlyAccess('_ggml_rope_ext');
var _ggml_rope_multi = Module['_ggml_rope_multi'] = makeInvalidEarlyAccess('_ggml_rope_multi');
var _ggml_argsort_top_k = Module['_ggml_argsort_top_k'] = makeInvalidEarlyAccess('_ggml_argsort_top_k');
var _ggml_add_id = Module['_ggml_add_id'] = makeInvalidEarlyAccess('_ggml_add_id');
var _ggml_swiglu_oai = Module['_ggml_swiglu_oai'] = makeInvalidEarlyAccess('_ggml_swiglu_oai');
var _ggml_sum_rows = Module['_ggml_sum_rows'] = makeInvalidEarlyAccess('_ggml_sum_rows');
var _ggml_step = Module['_ggml_step'] = makeInvalidEarlyAccess('_ggml_step');
var _ggml_element_size = Module['_ggml_element_size'] = makeInvalidEarlyAccess('_ggml_element_size');
var _ggml_l2_norm = Module['_ggml_l2_norm'] = makeInvalidEarlyAccess('_ggml_l2_norm');
var _ggml_geglu_swapped = Module['_ggml_geglu_swapped'] = makeInvalidEarlyAccess('_ggml_geglu_swapped');
var _ggml_cos = Module['_ggml_cos'] = makeInvalidEarlyAccess('_ggml_cos');
var _ggml_sin = Module['_ggml_sin'] = makeInvalidEarlyAccess('_ggml_sin');
var _ggml_sum = Module['_ggml_sum'] = makeInvalidEarlyAccess('_ggml_sum');
var _ggml_gelu_erf_inplace = Module['_ggml_gelu_erf_inplace'] = makeInvalidEarlyAccess('_ggml_gelu_erf_inplace');
var _ggml_sqrt = Module['_ggml_sqrt'] = makeInvalidEarlyAccess('_ggml_sqrt');
var _ggml_clamp = Module['_ggml_clamp'] = makeInvalidEarlyAccess('_ggml_clamp');
var _str_to_sd_type = Module['_str_to_sd_type'] = makeInvalidEarlyAccess('_str_to_sd_type');
var _ggml_argmax = Module['_ggml_argmax'] = makeInvalidEarlyAccess('_ggml_argmax');
var _ggml_arange = Module['_ggml_arange'] = makeInvalidEarlyAccess('_ggml_arange');
var _ggml_tanh_inplace = Module['_ggml_tanh_inplace'] = makeInvalidEarlyAccess('_ggml_tanh_inplace');
var _ggml_relu_inplace = Module['_ggml_relu_inplace'] = makeInvalidEarlyAccess('_ggml_relu_inplace');
var _ggml_mean = Module['_ggml_mean'] = makeInvalidEarlyAccess('_ggml_mean');
var _ggml_set_rows = Module['_ggml_set_rows'] = makeInvalidEarlyAccess('_ggml_set_rows');
var _ggml_conv_transpose_1d = Module['_ggml_conv_transpose_1d'] = makeInvalidEarlyAccess('_ggml_conv_transpose_1d');
var _ggml_diag_mask_inf = Module['_ggml_diag_mask_inf'] = makeInvalidEarlyAccess('_ggml_diag_mask_inf');
var _ggml_conv_1d_dw = Module['_ggml_conv_1d_dw'] = makeInvalidEarlyAccess('_ggml_conv_1d_dw');
var _ggml_sqr = Module['_ggml_sqr'] = makeInvalidEarlyAccess('_ggml_sqr');
var _ggml_log = Module['_ggml_log'] = makeInvalidEarlyAccess('_ggml_log');
var _ggml_log_set = Module['_ggml_log_set'] = makeInvalidEarlyAccess('_ggml_log_set');
var _ggml_time_us = Module['_ggml_time_us'] = makeInvalidEarlyAccess('_ggml_time_us');
var _sd_video_upscaler_ctx_params_init = Module['_sd_video_upscaler_ctx_params_init'] = makeInvalidEarlyAccess('_sd_video_upscaler_ctx_params_init');
var _sd_video_upscale_params_init = Module['_sd_video_upscale_params_init'] = makeInvalidEarlyAccess('_sd_video_upscale_params_init');
var _new_video_upscaler_ctx = Module['_new_video_upscaler_ctx'] = makeInvalidEarlyAccess('_new_video_upscaler_ctx');
var _upscale_video = Module['_upscale_video'] = makeInvalidEarlyAccess('_upscale_video');
var _free_video_upscaler_ctx = Module['_free_video_upscaler_ctx'] = makeInvalidEarlyAccess('_free_video_upscaler_ctx');
var _load_imatrix = Module['_load_imatrix'] = makeInvalidEarlyAccess('_load_imatrix');
var _save_imatrix = Module['_save_imatrix'] = makeInvalidEarlyAccess('_save_imatrix');
var _enable_imatrix_collection = Module['_enable_imatrix_collection'] = makeInvalidEarlyAccess('_enable_imatrix_collection');
var _disable_imatrix_collection = Module['_disable_imatrix_collection'] = makeInvalidEarlyAccess('_disable_imatrix_collection');
var _sd_rng_type_name = Module['_sd_rng_type_name'] = makeInvalidEarlyAccess('_sd_rng_type_name');
var _str_to_rng_type = Module['_str_to_rng_type'] = makeInvalidEarlyAccess('_str_to_rng_type');
var _sd_prediction_name = Module['_sd_prediction_name'] = makeInvalidEarlyAccess('_sd_prediction_name');
var _str_to_prediction = Module['_str_to_prediction'] = makeInvalidEarlyAccess('_str_to_prediction');
var _sd_preview_name = Module['_sd_preview_name'] = makeInvalidEarlyAccess('_sd_preview_name');
var _str_to_preview = Module['_str_to_preview'] = makeInvalidEarlyAccess('_str_to_preview');
var _sd_lora_apply_mode_name = Module['_sd_lora_apply_mode_name'] = makeInvalidEarlyAccess('_sd_lora_apply_mode_name');
var _str_to_lora_apply_mode = Module['_str_to_lora_apply_mode'] = makeInvalidEarlyAccess('_str_to_lora_apply_mode');
var _str_to_sd_hires_upscaler = Module['_str_to_sd_hires_upscaler'] = makeInvalidEarlyAccess('_str_to_sd_hires_upscaler');
var _str_to_sd_control_type = Module['_str_to_sd_control_type'] = makeInvalidEarlyAccess('_str_to_sd_control_type');
var _sd_cache_params_init = Module['_sd_cache_params_init'] = makeInvalidEarlyAccess('_sd_cache_params_init');
var _sd_hires_params_init = Module['_sd_hires_params_init'] = makeInvalidEarlyAccess('_sd_hires_params_init');
var _sd_browser_bf16_retention_version = Module['_sd_browser_bf16_retention_version'] = makeInvalidEarlyAccess('_sd_browser_bf16_retention_version');
var _sd_ctx_params_to_str = Module['_sd_ctx_params_to_str'] = makeInvalidEarlyAccess('_sd_ctx_params_to_str');
var _sd_sample_params_init = Module['_sd_sample_params_init'] = makeInvalidEarlyAccess('_sd_sample_params_init');
var _sd_sample_params_to_str = Module['_sd_sample_params_to_str'] = makeInvalidEarlyAccess('_sd_sample_params_to_str');
var _sd_img_gen_params_to_str = Module['_sd_img_gen_params_to_str'] = makeInvalidEarlyAccess('_sd_img_gen_params_to_str');
var _sd_vid_gen_params_init = Module['_sd_vid_gen_params_init'] = makeInvalidEarlyAccess('_sd_vid_gen_params_init');
var _sd_set_generation_progress_callback = Module['_sd_set_generation_progress_callback'] = makeInvalidEarlyAccess('_sd_set_generation_progress_callback');
var _new_sd_ctx = Module['_new_sd_ctx'] = makeInvalidEarlyAccess('_new_sd_ctx');
var _free_sd_ctx = Module['_free_sd_ctx'] = makeInvalidEarlyAccess('_free_sd_ctx');
var _sd_cancel_generation = Module['_sd_cancel_generation'] = makeInvalidEarlyAccess('_sd_cancel_generation');
var _sd_ctx_get_runtime_info = Module['_sd_ctx_get_runtime_info'] = makeInvalidEarlyAccess('_sd_ctx_get_runtime_info');
var _sd_ctx_get_memory_info = Module['_sd_ctx_get_memory_info'] = makeInvalidEarlyAccess('_sd_ctx_get_memory_info');
var _sd_ctx_get_params = Module['_sd_ctx_get_params'] = makeInvalidEarlyAccess('_sd_ctx_get_params');
var _sd_ctx_supports_image_generation = Module['_sd_ctx_supports_image_generation'] = makeInvalidEarlyAccess('_sd_ctx_supports_image_generation');
var _sd_ctx_supports_video_generation = Module['_sd_ctx_supports_video_generation'] = makeInvalidEarlyAccess('_sd_ctx_supports_video_generation');
var _sd_ctx_load_control_net = Module['_sd_ctx_load_control_net'] = makeInvalidEarlyAccess('_sd_ctx_load_control_net');
var _sd_ctx_unload_control_net = Module['_sd_ctx_unload_control_net'] = makeInvalidEarlyAccess('_sd_ctx_unload_control_net');
var _sd_ctx_has_control_net = Module['_sd_ctx_has_control_net'] = makeInvalidEarlyAccess('_sd_ctx_has_control_net');
var _sd_get_model_version_name = Module['_sd_get_model_version_name'] = makeInvalidEarlyAccess('_sd_get_model_version_name');
var _sd_get_default_sample_method = Module['_sd_get_default_sample_method'] = makeInvalidEarlyAccess('_sd_get_default_sample_method');
var _sd_get_default_scheduler = Module['_sd_get_default_scheduler'] = makeInvalidEarlyAccess('_sd_get_default_scheduler');
var _ggml_leaky_relu = Module['_ggml_leaky_relu'] = makeInvalidEarlyAccess('_ggml_leaky_relu');
var _generate_video = Module['_generate_video'] = makeInvalidEarlyAccess('_generate_video');
var _new_upscaler_ctx = Module['_new_upscaler_ctx'] = makeInvalidEarlyAccess('_new_upscaler_ctx');
var _get_upscale_factor = Module['_get_upscale_factor'] = makeInvalidEarlyAccess('_get_upscale_factor');
var _get_upscaler_model_scale = Module['_get_upscaler_model_scale'] = makeInvalidEarlyAccess('_get_upscaler_model_scale');
var _free_upscaler_ctx = Module['_free_upscaler_ctx'] = makeInvalidEarlyAccess('_free_upscaler_ctx');
var _sd_commit = Module['_sd_commit'] = makeInvalidEarlyAccess('_sd_commit');
var _sd_version = Module['_sd_version'] = makeInvalidEarlyAccess('_sd_version');
var _ggml_backend_device_register = Module['_ggml_backend_device_register'] = makeInvalidEarlyAccess('_ggml_backend_device_register');
var _ggml_backend_reg_count = Module['_ggml_backend_reg_count'] = makeInvalidEarlyAccess('_ggml_backend_reg_count');
var _ggml_backend_reg_get = Module['_ggml_backend_reg_get'] = makeInvalidEarlyAccess('_ggml_backend_reg_get');
var _ggml_backend_dev_by_name = Module['_ggml_backend_dev_by_name'] = makeInvalidEarlyAccess('_ggml_backend_dev_by_name');
var _ggml_backend_load = Module['_ggml_backend_load'] = makeInvalidEarlyAccess('_ggml_backend_load');
var _ggml_backend_unload = Module['_ggml_backend_unload'] = makeInvalidEarlyAccess('_ggml_backend_unload');
var _ggml_backend_load_all_from_path = Module['_ggml_backend_load_all_from_path'] = makeInvalidEarlyAccess('_ggml_backend_load_all_from_path');
var _ggml_backend_cpu_reg = Module['_ggml_backend_cpu_reg'] = makeInvalidEarlyAccess('_ggml_backend_cpu_reg');
var _ggml_get_type_traits_cpu = Module['_ggml_get_type_traits_cpu'] = makeInvalidEarlyAccess('_ggml_get_type_traits_cpu');
var _ggml_numa_init = Module['_ggml_numa_init'] = makeInvalidEarlyAccess('_ggml_numa_init');
var _ggml_is_numa = Module['_ggml_is_numa'] = makeInvalidEarlyAccess('_ggml_is_numa');
var _ggml_new_i32 = Module['_ggml_new_i32'] = makeInvalidEarlyAccess('_ggml_new_i32');
var _ggml_set_i32 = Module['_ggml_set_i32'] = makeInvalidEarlyAccess('_ggml_set_i32');
var _ggml_new_f32 = Module['_ggml_new_f32'] = makeInvalidEarlyAccess('_ggml_new_f32');
var _ggml_get_no_alloc = Module['_ggml_get_no_alloc'] = makeInvalidEarlyAccess('_ggml_get_no_alloc');
var _ggml_nrows = Module['_ggml_nrows'] = makeInvalidEarlyAccess('_ggml_nrows');
var _ggml_get_i32_1d = Module['_ggml_get_i32_1d'] = makeInvalidEarlyAccess('_ggml_get_i32_1d');
var _ggml_get_i32_nd = Module['_ggml_get_i32_nd'] = makeInvalidEarlyAccess('_ggml_get_i32_nd');
var _ggml_set_i32_1d = Module['_ggml_set_i32_1d'] = makeInvalidEarlyAccess('_ggml_set_i32_1d');
var _ggml_set_i32_nd = Module['_ggml_set_i32_nd'] = makeInvalidEarlyAccess('_ggml_set_i32_nd');
var _ggml_get_f32_1d = Module['_ggml_get_f32_1d'] = makeInvalidEarlyAccess('_ggml_get_f32_1d');
var _ggml_get_f32_nd = Module['_ggml_get_f32_nd'] = makeInvalidEarlyAccess('_ggml_get_f32_nd');
var _ggml_set_f32_1d = Module['_ggml_set_f32_1d'] = makeInvalidEarlyAccess('_ggml_set_f32_1d');
var _ggml_set_f32_nd = Module['_ggml_set_f32_nd'] = makeInvalidEarlyAccess('_ggml_set_f32_nd');
var _ggml_threadpool_free = Module['_ggml_threadpool_free'] = makeInvalidEarlyAccess('_ggml_threadpool_free');
var _ggml_threadpool_pause = Module['_ggml_threadpool_pause'] = makeInvalidEarlyAccess('_ggml_threadpool_pause');
var _ggml_threadpool_resume = Module['_ggml_threadpool_resume'] = makeInvalidEarlyAccess('_ggml_threadpool_resume');
var _ggml_is_empty = Module['_ggml_is_empty'] = makeInvalidEarlyAccess('_ggml_is_empty');
var _ggml_threadpool_new = Module['_ggml_threadpool_new'] = makeInvalidEarlyAccess('_ggml_threadpool_new');
var _ggml_graph_compute = Module['_ggml_graph_compute'] = makeInvalidEarlyAccess('_ggml_graph_compute');
var _ggml_cpu_init = Module['_ggml_cpu_init'] = makeInvalidEarlyAccess('_ggml_cpu_init');
var _ggml_new_buffer = Module['_ggml_new_buffer'] = makeInvalidEarlyAccess('_ggml_new_buffer');
var _ggml_cpu_fp32_to_fp32 = Module['_ggml_cpu_fp32_to_fp32'] = makeInvalidEarlyAccess('_ggml_cpu_fp32_to_fp32');
var _ggml_cpu_fp32_to_fp16 = Module['_ggml_cpu_fp32_to_fp16'] = makeInvalidEarlyAccess('_ggml_cpu_fp32_to_fp16');
var _ggml_cpu_fp16_to_fp32 = Module['_ggml_cpu_fp16_to_fp32'] = makeInvalidEarlyAccess('_ggml_cpu_fp16_to_fp32');
var _ggml_cpu_fp32_to_bf16 = Module['_ggml_cpu_fp32_to_bf16'] = makeInvalidEarlyAccess('_ggml_cpu_fp32_to_bf16');
var _ggml_cpu_fp32_to_i32 = Module['_ggml_cpu_fp32_to_i32'] = makeInvalidEarlyAccess('_ggml_cpu_fp32_to_i32');
var _ggml_cpu_bf16_to_fp32 = Module['_ggml_cpu_bf16_to_fp32'] = makeInvalidEarlyAccess('_ggml_cpu_bf16_to_fp32');
var _ggml_cpu_has_avx = Module['_ggml_cpu_has_avx'] = makeInvalidEarlyAccess('_ggml_cpu_has_avx');
var _ggml_cpu_has_avx_vnni = Module['_ggml_cpu_has_avx_vnni'] = makeInvalidEarlyAccess('_ggml_cpu_has_avx_vnni');
var _ggml_cpu_has_avx2 = Module['_ggml_cpu_has_avx2'] = makeInvalidEarlyAccess('_ggml_cpu_has_avx2');
var _ggml_cpu_has_avx512 = Module['_ggml_cpu_has_avx512'] = makeInvalidEarlyAccess('_ggml_cpu_has_avx512');
var _ggml_cpu_has_avx512_vbmi = Module['_ggml_cpu_has_avx512_vbmi'] = makeInvalidEarlyAccess('_ggml_cpu_has_avx512_vbmi');
var _ggml_cpu_has_avx512_vnni = Module['_ggml_cpu_has_avx512_vnni'] = makeInvalidEarlyAccess('_ggml_cpu_has_avx512_vnni');
var _ggml_cpu_has_avx512_bf16 = Module['_ggml_cpu_has_avx512_bf16'] = makeInvalidEarlyAccess('_ggml_cpu_has_avx512_bf16');
var _ggml_cpu_has_amx_int8 = Module['_ggml_cpu_has_amx_int8'] = makeInvalidEarlyAccess('_ggml_cpu_has_amx_int8');
var _ggml_cpu_has_bmi2 = Module['_ggml_cpu_has_bmi2'] = makeInvalidEarlyAccess('_ggml_cpu_has_bmi2');
var _ggml_cpu_has_fma = Module['_ggml_cpu_has_fma'] = makeInvalidEarlyAccess('_ggml_cpu_has_fma');
var _ggml_cpu_has_arm_fma = Module['_ggml_cpu_has_arm_fma'] = makeInvalidEarlyAccess('_ggml_cpu_has_arm_fma');
var _ggml_cpu_has_riscv_v = Module['_ggml_cpu_has_riscv_v'] = makeInvalidEarlyAccess('_ggml_cpu_has_riscv_v');
var _ggml_cpu_get_rvv_vlen = Module['_ggml_cpu_get_rvv_vlen'] = makeInvalidEarlyAccess('_ggml_cpu_get_rvv_vlen');
var _ggml_cpu_has_f16c = Module['_ggml_cpu_has_f16c'] = makeInvalidEarlyAccess('_ggml_cpu_has_f16c');
var _ggml_cpu_has_fp16_va = Module['_ggml_cpu_has_fp16_va'] = makeInvalidEarlyAccess('_ggml_cpu_has_fp16_va');
var _ggml_cpu_has_wasm_simd = Module['_ggml_cpu_has_wasm_simd'] = makeInvalidEarlyAccess('_ggml_cpu_has_wasm_simd');
var _ggml_cpu_has_llamafile = Module['_ggml_cpu_has_llamafile'] = makeInvalidEarlyAccess('_ggml_cpu_has_llamafile');
var _ggml_cpu_has_sse3 = Module['_ggml_cpu_has_sse3'] = makeInvalidEarlyAccess('_ggml_cpu_has_sse3');
var _ggml_cpu_has_ssse3 = Module['_ggml_cpu_has_ssse3'] = makeInvalidEarlyAccess('_ggml_cpu_has_ssse3');
var _ggml_cpu_has_vsx = Module['_ggml_cpu_has_vsx'] = makeInvalidEarlyAccess('_ggml_cpu_has_vsx');
var _ggml_cpu_has_vxe = Module['_ggml_cpu_has_vxe'] = makeInvalidEarlyAccess('_ggml_cpu_has_vxe');
var _ggml_cpu_has_neon = Module['_ggml_cpu_has_neon'] = makeInvalidEarlyAccess('_ggml_cpu_has_neon');
var _ggml_cpu_has_dotprod = Module['_ggml_cpu_has_dotprod'] = makeInvalidEarlyAccess('_ggml_cpu_has_dotprod');
var _ggml_cpu_has_sve = Module['_ggml_cpu_has_sve'] = makeInvalidEarlyAccess('_ggml_cpu_has_sve');
var _ggml_cpu_has_matmul_int8 = Module['_ggml_cpu_has_matmul_int8'] = makeInvalidEarlyAccess('_ggml_cpu_has_matmul_int8');
var _ggml_cpu_get_sve_cnt = Module['_ggml_cpu_get_sve_cnt'] = makeInvalidEarlyAccess('_ggml_cpu_get_sve_cnt');
var _ggml_cpu_has_sme = Module['_ggml_cpu_has_sme'] = makeInvalidEarlyAccess('_ggml_cpu_has_sme');
var _ggml_cpu_has_sme2 = Module['_ggml_cpu_has_sme2'] = makeInvalidEarlyAccess('_ggml_cpu_has_sme2');
var _ggml_guid_matches = Module['_ggml_guid_matches'] = makeInvalidEarlyAccess('_ggml_guid_matches');
var _ggml_backend_cpu_set_threadpool = Module['_ggml_backend_cpu_set_threadpool'] = makeInvalidEarlyAccess('_ggml_backend_cpu_set_threadpool');
var _ggml_backend_cpu_set_abort_callback = Module['_ggml_backend_cpu_set_abort_callback'] = makeInvalidEarlyAccess('_ggml_backend_cpu_set_abort_callback');
var _ggml_backend_cpu_set_use_ref = Module['_ggml_backend_cpu_set_use_ref'] = makeInvalidEarlyAccess('_ggml_backend_cpu_set_use_ref');
var _ggml_backend_cpu_buffer_type = Module['_ggml_backend_cpu_buffer_type'] = makeInvalidEarlyAccess('_ggml_backend_cpu_buffer_type');
var _ggml_can_repeat = Module['_ggml_can_repeat'] = makeInvalidEarlyAccess('_ggml_can_repeat');
var _ggml_is_contiguous_rows = Module['_ggml_is_contiguous_rows'] = makeInvalidEarlyAccess('_ggml_is_contiguous_rows');
var _ggml_is_scalar = Module['_ggml_is_scalar'] = makeInvalidEarlyAccess('_ggml_is_scalar');
var _ggml_rope_yarn_corr_dims = Module['_ggml_rope_yarn_corr_dims'] = makeInvalidEarlyAccess('_ggml_rope_yarn_corr_dims');
var _ggml_is_contiguous_channels = Module['_ggml_is_contiguous_channels'] = makeInvalidEarlyAccess('_ggml_is_contiguous_channels');
var _ggml_get_data_f32 = Module['_ggml_get_data_f32'] = makeInvalidEarlyAccess('_ggml_get_data_f32');
var _ggml_are_same_stride = Module['_ggml_are_same_stride'] = makeInvalidEarlyAccess('_ggml_are_same_stride');
var _ggml_unary_op_name = Module['_ggml_unary_op_name'] = makeInvalidEarlyAccess('_ggml_unary_op_name');
var _ggml_set_abort_callback = Module['_ggml_set_abort_callback'] = makeInvalidEarlyAccess('_ggml_set_abort_callback');
var _ggml_fp32_to_bf16_row_ref = Module['_ggml_fp32_to_bf16_row_ref'] = makeInvalidEarlyAccess('_ggml_fp32_to_bf16_row_ref');
var _ggml_version = Module['_ggml_version'] = makeInvalidEarlyAccess('_ggml_version');
var _ggml_commit = Module['_ggml_commit'] = makeInvalidEarlyAccess('_ggml_commit');
var _ggml_time_init = Module['_ggml_time_init'] = makeInvalidEarlyAccess('_ggml_time_init');
var _ggml_cycles = Module['_ggml_cycles'] = makeInvalidEarlyAccess('_ggml_cycles');
var _ggml_cycles_per_ms = Module['_ggml_cycles_per_ms'] = makeInvalidEarlyAccess('_ggml_cycles_per_ms');
var _ggml_print_object = Module['_ggml_print_object'] = makeInvalidEarlyAccess('_ggml_print_object');
var _ggml_print_objects = Module['_ggml_print_objects'] = makeInvalidEarlyAccess('_ggml_print_objects');
var _ggml_nbytes_pad = Module['_ggml_nbytes_pad'] = makeInvalidEarlyAccess('_ggml_nbytes_pad');
var _ggml_op_symbol = Module['_ggml_op_symbol'] = makeInvalidEarlyAccess('_ggml_op_symbol');
var _ggml_glu_op_name = Module['_ggml_glu_op_name'] = makeInvalidEarlyAccess('_ggml_glu_op_name');
var _ggml_op_desc = Module['_ggml_op_desc'] = makeInvalidEarlyAccess('_ggml_op_desc');
var _ggml_is_matrix = Module['_ggml_is_matrix'] = makeInvalidEarlyAccess('_ggml_is_matrix');
var _ggml_is_3d = Module['_ggml_is_3d'] = makeInvalidEarlyAccess('_ggml_is_3d');
var _ggml_ftype_to_ggml_type = Module['_ggml_ftype_to_ggml_type'] = makeInvalidEarlyAccess('_ggml_ftype_to_ggml_type');
var _ggml_is_contiguous_0 = Module['_ggml_is_contiguous_0'] = makeInvalidEarlyAccess('_ggml_is_contiguous_0');
var _ggml_is_contiguous_2 = Module['_ggml_is_contiguous_2'] = makeInvalidEarlyAccess('_ggml_is_contiguous_2');
var _ggml_is_contiguous_to_1 = Module['_ggml_is_contiguous_to_1'] = makeInvalidEarlyAccess('_ggml_is_contiguous_to_1');
var _ggml_is_contiguous_to_2 = Module['_ggml_is_contiguous_to_2'] = makeInvalidEarlyAccess('_ggml_is_contiguous_to_2');
var _ggml_is_contiguous_to_3 = Module['_ggml_is_contiguous_to_3'] = makeInvalidEarlyAccess('_ggml_is_contiguous_to_3');
var _ggml_is_contiguously_allocated = Module['_ggml_is_contiguously_allocated'] = makeInvalidEarlyAccess('_ggml_is_contiguously_allocated');
var _ggml_is_permuted = Module['_ggml_is_permuted'] = makeInvalidEarlyAccess('_ggml_is_permuted');
var _ggml_is_view = Module['_ggml_is_view'] = makeInvalidEarlyAccess('_ggml_is_view');
var _ggml_reset = Module['_ggml_reset'] = makeInvalidEarlyAccess('_ggml_reset');
var _ggml_used_mem = Module['_ggml_used_mem'] = makeInvalidEarlyAccess('_ggml_used_mem');
var _ggml_set_no_alloc = Module['_ggml_set_no_alloc'] = makeInvalidEarlyAccess('_ggml_set_no_alloc');
var _ggml_get_mem_buffer = Module['_ggml_get_mem_buffer'] = makeInvalidEarlyAccess('_ggml_get_mem_buffer');
var _ggml_get_mem_size = Module['_ggml_get_mem_size'] = makeInvalidEarlyAccess('_ggml_get_mem_size');
var _ggml_get_max_tensor_size = Module['_ggml_get_max_tensor_size'] = makeInvalidEarlyAccess('_ggml_get_max_tensor_size');
var _ggml_get_data = Module['_ggml_get_data'] = makeInvalidEarlyAccess('_ggml_get_data');
var _ggml_view_tensor = Module['_ggml_view_tensor'] = makeInvalidEarlyAccess('_ggml_view_tensor');
var _ggml_dup = Module['_ggml_dup'] = makeInvalidEarlyAccess('_ggml_dup');
var _ggml_dup_inplace = Module['_ggml_dup_inplace'] = makeInvalidEarlyAccess('_ggml_dup_inplace');
var _ggml_add_cast = Module['_ggml_add_cast'] = makeInvalidEarlyAccess('_ggml_add_cast');
var _ggml_acc = Module['_ggml_acc'] = makeInvalidEarlyAccess('_ggml_acc');
var _ggml_acc_inplace = Module['_ggml_acc_inplace'] = makeInvalidEarlyAccess('_ggml_acc_inplace');
var _ggml_sub_inplace = Module['_ggml_sub_inplace'] = makeInvalidEarlyAccess('_ggml_sub_inplace');
var _ggml_div_inplace = Module['_ggml_div_inplace'] = makeInvalidEarlyAccess('_ggml_div_inplace');
var _ggml_sqr_inplace = Module['_ggml_sqr_inplace'] = makeInvalidEarlyAccess('_ggml_sqr_inplace');
var _ggml_sqrt_inplace = Module['_ggml_sqrt_inplace'] = makeInvalidEarlyAccess('_ggml_sqrt_inplace');
var _ggml_log_inplace = Module['_ggml_log_inplace'] = makeInvalidEarlyAccess('_ggml_log_inplace');
var _ggml_expm1 = Module['_ggml_expm1'] = makeInvalidEarlyAccess('_ggml_expm1');
var _ggml_unary = Module['_ggml_unary'] = makeInvalidEarlyAccess('_ggml_unary');
var _ggml_expm1_inplace = Module['_ggml_expm1_inplace'] = makeInvalidEarlyAccess('_ggml_expm1_inplace');
var _ggml_unary_inplace = Module['_ggml_unary_inplace'] = makeInvalidEarlyAccess('_ggml_unary_inplace');
var _ggml_softplus_inplace = Module['_ggml_softplus_inplace'] = makeInvalidEarlyAccess('_ggml_softplus_inplace');
var _ggml_sin_inplace = Module['_ggml_sin_inplace'] = makeInvalidEarlyAccess('_ggml_sin_inplace');
var _ggml_cos_inplace = Module['_ggml_cos_inplace'] = makeInvalidEarlyAccess('_ggml_cos_inplace');
var _ggml_cumsum = Module['_ggml_cumsum'] = makeInvalidEarlyAccess('_ggml_cumsum');
var _ggml_count_equal = Module['_ggml_count_equal'] = makeInvalidEarlyAccess('_ggml_count_equal');
var _ggml_repeat_back = Module['_ggml_repeat_back'] = makeInvalidEarlyAccess('_ggml_repeat_back');
var _ggml_abs = Module['_ggml_abs'] = makeInvalidEarlyAccess('_ggml_abs');
var _ggml_abs_inplace = Module['_ggml_abs_inplace'] = makeInvalidEarlyAccess('_ggml_abs_inplace');
var _ggml_sgn = Module['_ggml_sgn'] = makeInvalidEarlyAccess('_ggml_sgn');
var _ggml_sgn_inplace = Module['_ggml_sgn_inplace'] = makeInvalidEarlyAccess('_ggml_sgn_inplace');
var _ggml_neg_inplace = Module['_ggml_neg_inplace'] = makeInvalidEarlyAccess('_ggml_neg_inplace');
var _ggml_step_inplace = Module['_ggml_step_inplace'] = makeInvalidEarlyAccess('_ggml_step_inplace');
var _ggml_elu = Module['_ggml_elu'] = makeInvalidEarlyAccess('_ggml_elu');
var _ggml_elu_inplace = Module['_ggml_elu_inplace'] = makeInvalidEarlyAccess('_ggml_elu_inplace');
var _ggml_relu = Module['_ggml_relu'] = makeInvalidEarlyAccess('_ggml_relu');
var _ggml_sigmoid_inplace = Module['_ggml_sigmoid_inplace'] = makeInvalidEarlyAccess('_ggml_sigmoid_inplace');
var _ggml_xielu = Module['_ggml_xielu'] = makeInvalidEarlyAccess('_ggml_xielu');
var _ggml_silu_back = Module['_ggml_silu_back'] = makeInvalidEarlyAccess('_ggml_silu_back');
var _ggml_hardswish = Module['_ggml_hardswish'] = makeInvalidEarlyAccess('_ggml_hardswish');
var _ggml_hardsigmoid = Module['_ggml_hardsigmoid'] = makeInvalidEarlyAccess('_ggml_hardsigmoid');
var _ggml_exp_inplace = Module['_ggml_exp_inplace'] = makeInvalidEarlyAccess('_ggml_exp_inplace');
var _ggml_floor = Module['_ggml_floor'] = makeInvalidEarlyAccess('_ggml_floor');
var _ggml_floor_inplace = Module['_ggml_floor_inplace'] = makeInvalidEarlyAccess('_ggml_floor_inplace');
var _ggml_ceil = Module['_ggml_ceil'] = makeInvalidEarlyAccess('_ggml_ceil');
var _ggml_ceil_inplace = Module['_ggml_ceil_inplace'] = makeInvalidEarlyAccess('_ggml_ceil_inplace');
var _ggml_round = Module['_ggml_round'] = makeInvalidEarlyAccess('_ggml_round');
var _ggml_round_inplace = Module['_ggml_round_inplace'] = makeInvalidEarlyAccess('_ggml_round_inplace');
var _ggml_trunc = Module['_ggml_trunc'] = makeInvalidEarlyAccess('_ggml_trunc');
var _ggml_trunc_inplace = Module['_ggml_trunc_inplace'] = makeInvalidEarlyAccess('_ggml_trunc_inplace');
var _ggml_glu = Module['_ggml_glu'] = makeInvalidEarlyAccess('_ggml_glu');
var _ggml_glu_split = Module['_ggml_glu_split'] = makeInvalidEarlyAccess('_ggml_glu_split');
var _ggml_reglu = Module['_ggml_reglu'] = makeInvalidEarlyAccess('_ggml_reglu');
var _ggml_reglu_swapped = Module['_ggml_reglu_swapped'] = makeInvalidEarlyAccess('_ggml_reglu_swapped');
var _ggml_reglu_split = Module['_ggml_reglu_split'] = makeInvalidEarlyAccess('_ggml_reglu_split');
var _ggml_geglu = Module['_ggml_geglu'] = makeInvalidEarlyAccess('_ggml_geglu');
var _ggml_geglu_erf = Module['_ggml_geglu_erf'] = makeInvalidEarlyAccess('_ggml_geglu_erf');
var _ggml_geglu_erf_swapped = Module['_ggml_geglu_erf_swapped'] = makeInvalidEarlyAccess('_ggml_geglu_erf_swapped');
var _ggml_geglu_erf_split = Module['_ggml_geglu_erf_split'] = makeInvalidEarlyAccess('_ggml_geglu_erf_split');
var _ggml_geglu_quick = Module['_ggml_geglu_quick'] = makeInvalidEarlyAccess('_ggml_geglu_quick');
var _ggml_geglu_quick_swapped = Module['_ggml_geglu_quick_swapped'] = makeInvalidEarlyAccess('_ggml_geglu_quick_swapped');
var _ggml_geglu_quick_split = Module['_ggml_geglu_quick_split'] = makeInvalidEarlyAccess('_ggml_geglu_quick_split');
var _ggml_swiglu_clamp = Module['_ggml_swiglu_clamp'] = makeInvalidEarlyAccess('_ggml_swiglu_clamp');
var _ggml_rms_norm_back = Module['_ggml_rms_norm_back'] = makeInvalidEarlyAccess('_ggml_rms_norm_back');
var _ggml_group_norm_inplace = Module['_ggml_group_norm_inplace'] = makeInvalidEarlyAccess('_ggml_group_norm_inplace');
var _ggml_l2_norm_inplace = Module['_ggml_l2_norm_inplace'] = makeInvalidEarlyAccess('_ggml_l2_norm_inplace');
var _ggml_prec_set_src = Module['_ggml_prec_set_src'] = makeInvalidEarlyAccess('_ggml_prec_set_src');
var _ggml_mul_mat_set_hint = Module['_ggml_mul_mat_set_hint'] = makeInvalidEarlyAccess('_ggml_mul_mat_set_hint');
var _ggml_out_prod = Module['_ggml_out_prod'] = makeInvalidEarlyAccess('_ggml_out_prod');
var _ggml_scale_bias_inplace = Module['_ggml_scale_bias_inplace'] = makeInvalidEarlyAccess('_ggml_scale_bias_inplace');
var _ggml_set = Module['_ggml_set'] = makeInvalidEarlyAccess('_ggml_set');
var _ggml_set_1d = Module['_ggml_set_1d'] = makeInvalidEarlyAccess('_ggml_set_1d');
var _ggml_set_1d_inplace = Module['_ggml_set_1d_inplace'] = makeInvalidEarlyAccess('_ggml_set_1d_inplace');
var _ggml_set_2d = Module['_ggml_set_2d'] = makeInvalidEarlyAccess('_ggml_set_2d');
var _ggml_set_2d_inplace = Module['_ggml_set_2d_inplace'] = makeInvalidEarlyAccess('_ggml_set_2d_inplace');
var _ggml_cont_1d = Module['_ggml_cont_1d'] = makeInvalidEarlyAccess('_ggml_cont_1d');
var _ggml_cont_4d = Module['_ggml_cont_4d'] = makeInvalidEarlyAccess('_ggml_cont_4d');
var _ggml_cont_2d = Module['_ggml_cont_2d'] = makeInvalidEarlyAccess('_ggml_cont_2d');
var _ggml_cont_3d = Module['_ggml_cont_3d'] = makeInvalidEarlyAccess('_ggml_cont_3d');
var _ggml_get_rows_back = Module['_ggml_get_rows_back'] = makeInvalidEarlyAccess('_ggml_get_rows_back');
var _ggml_diag = Module['_ggml_diag'] = makeInvalidEarlyAccess('_ggml_diag');
var _ggml_diag_mask_inf_inplace = Module['_ggml_diag_mask_inf_inplace'] = makeInvalidEarlyAccess('_ggml_diag_mask_inf_inplace');
var _ggml_diag_mask_zero = Module['_ggml_diag_mask_zero'] = makeInvalidEarlyAccess('_ggml_diag_mask_zero');
var _ggml_diag_mask_zero_inplace = Module['_ggml_diag_mask_zero_inplace'] = makeInvalidEarlyAccess('_ggml_diag_mask_zero_inplace');
var _ggml_clamp_inplace = Module['_ggml_clamp_inplace'] = makeInvalidEarlyAccess('_ggml_clamp_inplace');
var _ggml_soft_max_ext_back = Module['_ggml_soft_max_ext_back'] = makeInvalidEarlyAccess('_ggml_soft_max_ext_back');
var _ggml_soft_max_ext_back_inplace = Module['_ggml_soft_max_ext_back_inplace'] = makeInvalidEarlyAccess('_ggml_soft_max_ext_back_inplace');
var _ggml_rope = Module['_ggml_rope'] = makeInvalidEarlyAccess('_ggml_rope');
var _ggml_rope_multi_inplace = Module['_ggml_rope_multi_inplace'] = makeInvalidEarlyAccess('_ggml_rope_multi_inplace');
var _ggml_rope_inplace = Module['_ggml_rope_inplace'] = makeInvalidEarlyAccess('_ggml_rope_inplace');
var _ggml_rope_ext_inplace = Module['_ggml_rope_ext_inplace'] = makeInvalidEarlyAccess('_ggml_rope_ext_inplace');
var _ggml_rope_ext_back = Module['_ggml_rope_ext_back'] = makeInvalidEarlyAccess('_ggml_rope_ext_back');
var _ggml_rope_multi_back = Module['_ggml_rope_multi_back'] = makeInvalidEarlyAccess('_ggml_rope_multi_back');
var _ggml_rope_set_offset = Module['_ggml_rope_set_offset'] = makeInvalidEarlyAccess('_ggml_rope_set_offset');
var _ggml_im2col_back = Module['_ggml_im2col_back'] = makeInvalidEarlyAccess('_ggml_im2col_back');
var _ggml_conv_1d_ph = Module['_ggml_conv_1d_ph'] = makeInvalidEarlyAccess('_ggml_conv_1d_ph');
var _ggml_conv_1d_dw_ph = Module['_ggml_conv_1d_dw_ph'] = makeInvalidEarlyAccess('_ggml_conv_1d_dw_ph');
var _ggml_col2im_1d = Module['_ggml_col2im_1d'] = makeInvalidEarlyAccess('_ggml_col2im_1d');
var _ggml_conv_2d_sk_p0 = Module['_ggml_conv_2d_sk_p0'] = makeInvalidEarlyAccess('_ggml_conv_2d_sk_p0');
var _ggml_conv_2d_s1_ph = Module['_ggml_conv_2d_s1_ph'] = makeInvalidEarlyAccess('_ggml_conv_2d_s1_ph');
var _ggml_conv_transpose_2d_p0 = Module['_ggml_conv_transpose_2d_p0'] = makeInvalidEarlyAccess('_ggml_conv_transpose_2d_p0');
var _ggml_pool_1d = Module['_ggml_pool_1d'] = makeInvalidEarlyAccess('_ggml_pool_1d');
var _ggml_pool_2d_back = Module['_ggml_pool_2d_back'] = makeInvalidEarlyAccess('_ggml_pool_2d_back');
var _ggml_pad_circular = Module['_ggml_pad_circular'] = makeInvalidEarlyAccess('_ggml_pad_circular');
var _ggml_pad_reflect_1d = Module['_ggml_pad_reflect_1d'] = makeInvalidEarlyAccess('_ggml_pad_reflect_1d');
var _ggml_tri = Module['_ggml_tri'] = makeInvalidEarlyAccess('_ggml_tri');
var _ggml_fill = Module['_ggml_fill'] = makeInvalidEarlyAccess('_ggml_fill');
var _ggml_fill_inplace = Module['_ggml_fill_inplace'] = makeInvalidEarlyAccess('_ggml_fill_inplace');
var _ggml_argsort = Module['_ggml_argsort'] = makeInvalidEarlyAccess('_ggml_argsort');
var _ggml_top_k = Module['_ggml_top_k'] = makeInvalidEarlyAccess('_ggml_top_k');
var _ggml_flash_attn_ext_get_prec = Module['_ggml_flash_attn_ext_get_prec'] = makeInvalidEarlyAccess('_ggml_flash_attn_ext_get_prec');
var _ggml_flash_attn_ext_set_n_kv_max = Module['_ggml_flash_attn_ext_set_n_kv_max'] = makeInvalidEarlyAccess('_ggml_flash_attn_ext_set_n_kv_max');
var _ggml_flash_attn_back = Module['_ggml_flash_attn_back'] = makeInvalidEarlyAccess('_ggml_flash_attn_back');
var _ggml_ssm_conv = Module['_ggml_ssm_conv'] = makeInvalidEarlyAccess('_ggml_ssm_conv');
var _ggml_ssm_scan = Module['_ggml_ssm_scan'] = makeInvalidEarlyAccess('_ggml_ssm_scan');
var _ggml_win_part = Module['_ggml_win_part'] = makeInvalidEarlyAccess('_ggml_win_part');
var _ggml_win_unpart = Module['_ggml_win_unpart'] = makeInvalidEarlyAccess('_ggml_win_unpart');
var _ggml_get_rel_pos = Module['_ggml_get_rel_pos'] = makeInvalidEarlyAccess('_ggml_get_rel_pos');
var _ggml_add_rel_pos = Module['_ggml_add_rel_pos'] = makeInvalidEarlyAccess('_ggml_add_rel_pos');
var _ggml_add_rel_pos_inplace = Module['_ggml_add_rel_pos_inplace'] = makeInvalidEarlyAccess('_ggml_add_rel_pos_inplace');
var _ggml_rwkv_wkv6 = Module['_ggml_rwkv_wkv6'] = makeInvalidEarlyAccess('_ggml_rwkv_wkv6');
var _ggml_gated_linear_attn = Module['_ggml_gated_linear_attn'] = makeInvalidEarlyAccess('_ggml_gated_linear_attn');
var _ggml_rwkv_wkv7 = Module['_ggml_rwkv_wkv7'] = makeInvalidEarlyAccess('_ggml_rwkv_wkv7');
var _ggml_map_custom1 = Module['_ggml_map_custom1'] = makeInvalidEarlyAccess('_ggml_map_custom1');
var _ggml_map_custom1_inplace = Module['_ggml_map_custom1_inplace'] = makeInvalidEarlyAccess('_ggml_map_custom1_inplace');
var _ggml_map_custom2 = Module['_ggml_map_custom2'] = makeInvalidEarlyAccess('_ggml_map_custom2');
var _ggml_map_custom2_inplace = Module['_ggml_map_custom2_inplace'] = makeInvalidEarlyAccess('_ggml_map_custom2_inplace');
var _ggml_map_custom3 = Module['_ggml_map_custom3'] = makeInvalidEarlyAccess('_ggml_map_custom3');
var _ggml_map_custom3_inplace = Module['_ggml_map_custom3_inplace'] = makeInvalidEarlyAccess('_ggml_map_custom3_inplace');
var _ggml_custom_inplace = Module['_ggml_custom_inplace'] = makeInvalidEarlyAccess('_ggml_custom_inplace');
var _ggml_cross_entropy_loss = Module['_ggml_cross_entropy_loss'] = makeInvalidEarlyAccess('_ggml_cross_entropy_loss');
var _ggml_cross_entropy_loss_back = Module['_ggml_cross_entropy_loss_back'] = makeInvalidEarlyAccess('_ggml_cross_entropy_loss_back');
var _ggml_opt_step_adamw = Module['_ggml_opt_step_adamw'] = makeInvalidEarlyAccess('_ggml_opt_step_adamw');
var _ggml_opt_step_sgd = Module['_ggml_opt_step_sgd'] = makeInvalidEarlyAccess('_ggml_opt_step_sgd');
var _ggml_solve_tri = Module['_ggml_solve_tri'] = makeInvalidEarlyAccess('_ggml_solve_tri');
var _ggml_lightning_indexer = Module['_ggml_lightning_indexer'] = makeInvalidEarlyAccess('_ggml_lightning_indexer');
var _ggml_dsv4_hc_comb = Module['_ggml_dsv4_hc_comb'] = makeInvalidEarlyAccess('_ggml_dsv4_hc_comb');
var _ggml_dsv4_hc_pre = Module['_ggml_dsv4_hc_pre'] = makeInvalidEarlyAccess('_ggml_dsv4_hc_pre');
var _ggml_dsv4_hc_post = Module['_ggml_dsv4_hc_post'] = makeInvalidEarlyAccess('_ggml_dsv4_hc_post');
var _ggml_build_forward_order = Module['_ggml_build_forward_order'] = makeInvalidEarlyAccess('_ggml_build_forward_order');
var _ggml_build_backward_expand = Module['_ggml_build_backward_expand'] = makeInvalidEarlyAccess('_ggml_build_backward_expand');
var _ggml_graph_cpy = Module['_ggml_graph_cpy'] = makeInvalidEarlyAccess('_ggml_graph_cpy');
var _ggml_graph_dup = Module['_ggml_graph_dup'] = makeInvalidEarlyAccess('_ggml_graph_dup');
var _ggml_set_zero = Module['_ggml_set_zero'] = makeInvalidEarlyAccess('_ggml_set_zero');
var _ggml_backend_tensor_memset = Module['_ggml_backend_tensor_memset'] = makeInvalidEarlyAccess('_ggml_backend_tensor_memset');
var _ggml_graph_reset = Module['_ggml_graph_reset'] = makeInvalidEarlyAccess('_ggml_graph_reset');
var _ggml_graph_get_grad_acc = Module['_ggml_graph_get_grad_acc'] = makeInvalidEarlyAccess('_ggml_graph_get_grad_acc');
var _ggml_graph_size = Module['_ggml_graph_size'] = makeInvalidEarlyAccess('_ggml_graph_size');
var _ggml_graph_nodes = Module['_ggml_graph_nodes'] = makeInvalidEarlyAccess('_ggml_graph_nodes');
var _ggml_graph_get_tensor = Module['_ggml_graph_get_tensor'] = makeInvalidEarlyAccess('_ggml_graph_get_tensor');
var _ggml_graph_get_grad = Module['_ggml_graph_get_grad'] = makeInvalidEarlyAccess('_ggml_graph_get_grad');
var _ggml_graph_print = Module['_ggml_graph_print'] = makeInvalidEarlyAccess('_ggml_graph_print');
var _ggml_graph_dump_dot = Module['_ggml_graph_dump_dot'] = makeInvalidEarlyAccess('_ggml_graph_dump_dot');
var _ggml_set_loss = Module['_ggml_set_loss'] = makeInvalidEarlyAccess('_ggml_set_loss');
var _ggml_quantize_init = Module['_ggml_quantize_init'] = makeInvalidEarlyAccess('_ggml_quantize_init');
var _ggml_quantize_free = Module['_ggml_quantize_free'] = makeInvalidEarlyAccess('_ggml_quantize_free');
var _ggml_quantize_requires_imatrix = Module['_ggml_quantize_requires_imatrix'] = makeInvalidEarlyAccess('_ggml_quantize_requires_imatrix');
var _ggml_log_get = Module['_ggml_log_get'] = makeInvalidEarlyAccess('_ggml_log_get');
var _ggml_threadpool_params_init = Module['_ggml_threadpool_params_init'] = makeInvalidEarlyAccess('_ggml_threadpool_params_init');
var _ggml_threadpool_params_match = Module['_ggml_threadpool_params_match'] = makeInvalidEarlyAccess('_ggml_threadpool_params_match');
var _ggml_tallocr_alloc = Module['_ggml_tallocr_alloc'] = makeInvalidEarlyAccess('_ggml_tallocr_alloc');
var _ggml_gallocr_new_n = Module['_ggml_gallocr_new_n'] = makeInvalidEarlyAccess('_ggml_gallocr_new_n');
var _ggml_gallocr_reserve_n = Module['_ggml_gallocr_reserve_n'] = makeInvalidEarlyAccess('_ggml_gallocr_reserve_n');
var _ggml_gallocr_reserve = Module['_ggml_gallocr_reserve'] = makeInvalidEarlyAccess('_ggml_gallocr_reserve');
var _ggml_backend_buffer_reset = Module['_ggml_backend_buffer_reset'] = makeInvalidEarlyAccess('_ggml_backend_buffer_reset');
var _ggml_backend_view_init = Module['_ggml_backend_view_init'] = makeInvalidEarlyAccess('_ggml_backend_view_init');
var _ggml_gallocr_get_buffer_size = Module['_ggml_gallocr_get_buffer_size'] = makeInvalidEarlyAccess('_ggml_gallocr_get_buffer_size');
var _ggml_backend_alloc_ctx_tensors_from_buft_size = Module['_ggml_backend_alloc_ctx_tensors_from_buft_size'] = makeInvalidEarlyAccess('_ggml_backend_alloc_ctx_tensors_from_buft_size');
var _sd_bicore_set_buffer_callback_v1 = Module['_sd_bicore_set_buffer_callback_v1'] = makeInvalidEarlyAccess('_sd_bicore_set_buffer_callback_v1');
var _ggml_backend_buffer_name = Module['_ggml_backend_buffer_name'] = makeInvalidEarlyAccess('_ggml_backend_buffer_name');
var _ggml_backend_buffer_init_tensor = Module['_ggml_backend_buffer_init_tensor'] = makeInvalidEarlyAccess('_ggml_backend_buffer_init_tensor');
var _ggml_backend_buffer_clear = Module['_ggml_backend_buffer_clear'] = makeInvalidEarlyAccess('_ggml_backend_buffer_clear');
var _ggml_backend_buffer_get_max_size = Module['_ggml_backend_buffer_get_max_size'] = makeInvalidEarlyAccess('_ggml_backend_buffer_get_max_size');
var _ggml_backend_guid = Module['_ggml_backend_guid'] = makeInvalidEarlyAccess('_ggml_backend_guid');
var _ggml_backend_get_max_size = Module['_ggml_backend_get_max_size'] = makeInvalidEarlyAccess('_ggml_backend_get_max_size');
var _ggml_backend_tensor_set_2d_async = Module['_ggml_backend_tensor_set_2d_async'] = makeInvalidEarlyAccess('_ggml_backend_tensor_set_2d_async');
var _ggml_backend_tensor_get_2d_async = Module['_ggml_backend_tensor_get_2d_async'] = makeInvalidEarlyAccess('_ggml_backend_tensor_get_2d_async');
var _ggml_backend_tensor_set_2d = Module['_ggml_backend_tensor_set_2d'] = makeInvalidEarlyAccess('_ggml_backend_tensor_set_2d');
var _ggml_backend_tensor_get_2d = Module['_ggml_backend_tensor_get_2d'] = makeInvalidEarlyAccess('_ggml_backend_tensor_get_2d');
var _ggml_backend_graph_plan_create = Module['_ggml_backend_graph_plan_create'] = makeInvalidEarlyAccess('_ggml_backend_graph_plan_create');
var _ggml_backend_graph_plan_free = Module['_ggml_backend_graph_plan_free'] = makeInvalidEarlyAccess('_ggml_backend_graph_plan_free');
var _ggml_backend_graph_plan_compute = Module['_ggml_backend_graph_plan_compute'] = makeInvalidEarlyAccess('_ggml_backend_graph_plan_compute');
var _ggml_backend_dev_supports_buft = Module['_ggml_backend_dev_supports_buft'] = makeInvalidEarlyAccess('_ggml_backend_dev_supports_buft');
var _ggml_backend_offload_op = Module['_ggml_backend_offload_op'] = makeInvalidEarlyAccess('_ggml_backend_offload_op');
var _ggml_backend_dev_offload_op = Module['_ggml_backend_dev_offload_op'] = makeInvalidEarlyAccess('_ggml_backend_dev_offload_op');
var _ggml_backend_event_wait = Module['_ggml_backend_event_wait'] = makeInvalidEarlyAccess('_ggml_backend_event_wait');
var _ggml_backend_sched_split_graph = Module['_ggml_backend_sched_split_graph'] = makeInvalidEarlyAccess('_ggml_backend_sched_split_graph');
var _ggml_backend_sched_reserve = Module['_ggml_backend_sched_reserve'] = makeInvalidEarlyAccess('_ggml_backend_sched_reserve');
var _ggml_backend_sched_get_n_splits = Module['_ggml_backend_sched_get_n_splits'] = makeInvalidEarlyAccess('_ggml_backend_sched_get_n_splits');
var _ggml_backend_sched_get_n_copies = Module['_ggml_backend_sched_get_n_copies'] = makeInvalidEarlyAccess('_ggml_backend_sched_get_n_copies');
var _ggml_backend_sched_get_n_backends = Module['_ggml_backend_sched_get_n_backends'] = makeInvalidEarlyAccess('_ggml_backend_sched_get_n_backends');
var _ggml_backend_sched_get_backend = Module['_ggml_backend_sched_get_backend'] = makeInvalidEarlyAccess('_ggml_backend_sched_get_backend');
var _ggml_backend_sched_get_buffer_type = Module['_ggml_backend_sched_get_buffer_type'] = makeInvalidEarlyAccess('_ggml_backend_sched_get_buffer_type');
var _ggml_backend_compare_graph_backend = Module['_ggml_backend_compare_graph_backend'] = makeInvalidEarlyAccess('_ggml_backend_compare_graph_backend');
var _ggml_backend_meta_split_axis_name = Module['_ggml_backend_meta_split_axis_name'] = makeInvalidEarlyAccess('_ggml_backend_meta_split_axis_name');
var _ggml_backend_meta_device = Module['_ggml_backend_meta_device'] = makeInvalidEarlyAccess('_ggml_backend_meta_device');
var _ggml_validate_row_data = Module['_ggml_validate_row_data'] = makeInvalidEarlyAccess('_ggml_validate_row_data');
var _gguf_find_key = Module['_gguf_find_key'] = makeInvalidEarlyAccess('_gguf_find_key');
var _gguf_get_kv_type = Module['_gguf_get_kv_type'] = makeInvalidEarlyAccess('_gguf_get_kv_type');
var _gguf_type_name = Module['_gguf_type_name'] = makeInvalidEarlyAccess('_gguf_type_name');
var _gguf_get_val_u32 = Module['_gguf_get_val_u32'] = makeInvalidEarlyAccess('_gguf_get_val_u32');
var _strerror = makeInvalidEarlyAccess('_strerror');
var _gguf_get_version = Module['_gguf_get_version'] = makeInvalidEarlyAccess('_gguf_get_version');
var _gguf_get_alignment = Module['_gguf_get_alignment'] = makeInvalidEarlyAccess('_gguf_get_alignment');
var _gguf_get_data_offset = Module['_gguf_get_data_offset'] = makeInvalidEarlyAccess('_gguf_get_data_offset');
var _gguf_get_n_kv = Module['_gguf_get_n_kv'] = makeInvalidEarlyAccess('_gguf_get_n_kv');
var _gguf_get_key = Module['_gguf_get_key'] = makeInvalidEarlyAccess('_gguf_get_key');
var _gguf_get_arr_type = Module['_gguf_get_arr_type'] = makeInvalidEarlyAccess('_gguf_get_arr_type');
var _gguf_get_arr_data = Module['_gguf_get_arr_data'] = makeInvalidEarlyAccess('_gguf_get_arr_data');
var _gguf_get_arr_str = Module['_gguf_get_arr_str'] = makeInvalidEarlyAccess('_gguf_get_arr_str');
var _gguf_get_arr_n = Module['_gguf_get_arr_n'] = makeInvalidEarlyAccess('_gguf_get_arr_n');
var _gguf_get_val_u8 = Module['_gguf_get_val_u8'] = makeInvalidEarlyAccess('_gguf_get_val_u8');
var _gguf_get_val_i8 = Module['_gguf_get_val_i8'] = makeInvalidEarlyAccess('_gguf_get_val_i8');
var _gguf_get_val_u16 = Module['_gguf_get_val_u16'] = makeInvalidEarlyAccess('_gguf_get_val_u16');
var _gguf_get_val_i16 = Module['_gguf_get_val_i16'] = makeInvalidEarlyAccess('_gguf_get_val_i16');
var _gguf_get_val_i32 = Module['_gguf_get_val_i32'] = makeInvalidEarlyAccess('_gguf_get_val_i32');
var _gguf_get_val_f32 = Module['_gguf_get_val_f32'] = makeInvalidEarlyAccess('_gguf_get_val_f32');
var _gguf_get_val_u64 = Module['_gguf_get_val_u64'] = makeInvalidEarlyAccess('_gguf_get_val_u64');
var _gguf_get_val_i64 = Module['_gguf_get_val_i64'] = makeInvalidEarlyAccess('_gguf_get_val_i64');
var _gguf_get_val_f64 = Module['_gguf_get_val_f64'] = makeInvalidEarlyAccess('_gguf_get_val_f64');
var _gguf_get_val_bool = Module['_gguf_get_val_bool'] = makeInvalidEarlyAccess('_gguf_get_val_bool');
var _gguf_get_val_str = Module['_gguf_get_val_str'] = makeInvalidEarlyAccess('_gguf_get_val_str');
var _gguf_get_val_data = Module['_gguf_get_val_data'] = makeInvalidEarlyAccess('_gguf_get_val_data');
var _gguf_get_n_tensors = Module['_gguf_get_n_tensors'] = makeInvalidEarlyAccess('_gguf_get_n_tensors');
var _gguf_find_tensor = Module['_gguf_find_tensor'] = makeInvalidEarlyAccess('_gguf_find_tensor');
var _gguf_get_tensor_name = Module['_gguf_get_tensor_name'] = makeInvalidEarlyAccess('_gguf_get_tensor_name');
var _gguf_get_tensor_ne = Module['_gguf_get_tensor_ne'] = makeInvalidEarlyAccess('_gguf_get_tensor_ne');
var _gguf_get_tensor_type = Module['_gguf_get_tensor_type'] = makeInvalidEarlyAccess('_gguf_get_tensor_type');
var _gguf_get_tensor_size = Module['_gguf_get_tensor_size'] = makeInvalidEarlyAccess('_gguf_get_tensor_size');
var _gguf_remove_key = Module['_gguf_remove_key'] = makeInvalidEarlyAccess('_gguf_remove_key');
var _gguf_set_val_u8 = Module['_gguf_set_val_u8'] = makeInvalidEarlyAccess('_gguf_set_val_u8');
var _gguf_set_val_i8 = Module['_gguf_set_val_i8'] = makeInvalidEarlyAccess('_gguf_set_val_i8');
var _gguf_set_val_u16 = Module['_gguf_set_val_u16'] = makeInvalidEarlyAccess('_gguf_set_val_u16');
var _gguf_set_val_i16 = Module['_gguf_set_val_i16'] = makeInvalidEarlyAccess('_gguf_set_val_i16');
var _gguf_set_val_u32 = Module['_gguf_set_val_u32'] = makeInvalidEarlyAccess('_gguf_set_val_u32');
var _gguf_set_val_i32 = Module['_gguf_set_val_i32'] = makeInvalidEarlyAccess('_gguf_set_val_i32');
var _gguf_set_val_f32 = Module['_gguf_set_val_f32'] = makeInvalidEarlyAccess('_gguf_set_val_f32');
var _gguf_set_val_u64 = Module['_gguf_set_val_u64'] = makeInvalidEarlyAccess('_gguf_set_val_u64');
var _gguf_set_val_i64 = Module['_gguf_set_val_i64'] = makeInvalidEarlyAccess('_gguf_set_val_i64');
var _gguf_set_val_f64 = Module['_gguf_set_val_f64'] = makeInvalidEarlyAccess('_gguf_set_val_f64');
var _gguf_set_val_bool = Module['_gguf_set_val_bool'] = makeInvalidEarlyAccess('_gguf_set_val_bool');
var _gguf_set_val_str = Module['_gguf_set_val_str'] = makeInvalidEarlyAccess('_gguf_set_val_str');
var _gguf_set_arr_data = Module['_gguf_set_arr_data'] = makeInvalidEarlyAccess('_gguf_set_arr_data');
var _gguf_set_arr_str = Module['_gguf_set_arr_str'] = makeInvalidEarlyAccess('_gguf_set_arr_str');
var _gguf_set_kv = Module['_gguf_set_kv'] = makeInvalidEarlyAccess('_gguf_set_kv');
var _gguf_set_tensor_type = Module['_gguf_set_tensor_type'] = makeInvalidEarlyAccess('_gguf_set_tensor_type');
var _gguf_set_tensor_data = Module['_gguf_set_tensor_data'] = makeInvalidEarlyAccess('_gguf_set_tensor_data');
var _gguf_get_meta_data = Module['_gguf_get_meta_data'] = makeInvalidEarlyAccess('_gguf_get_meta_data');
var _emwgpuCreateBindGroup = makeInvalidEarlyAccess('_emwgpuCreateBindGroup');
var _emwgpuCreateBindGroupLayout = makeInvalidEarlyAccess('_emwgpuCreateBindGroupLayout');
var _emwgpuCreateCommandBuffer = makeInvalidEarlyAccess('_emwgpuCreateCommandBuffer');
var _emwgpuCreateCommandEncoder = makeInvalidEarlyAccess('_emwgpuCreateCommandEncoder');
var _emwgpuCreateComputePassEncoder = makeInvalidEarlyAccess('_emwgpuCreateComputePassEncoder');
var _emwgpuCreateComputePipeline = makeInvalidEarlyAccess('_emwgpuCreateComputePipeline');
var _emwgpuCreateExternalTexture = makeInvalidEarlyAccess('_emwgpuCreateExternalTexture');
var _emwgpuCreatePipelineLayout = makeInvalidEarlyAccess('_emwgpuCreatePipelineLayout');
var _emwgpuCreateQuerySet = makeInvalidEarlyAccess('_emwgpuCreateQuerySet');
var _emwgpuCreateRenderBundle = makeInvalidEarlyAccess('_emwgpuCreateRenderBundle');
var _emwgpuCreateRenderBundleEncoder = makeInvalidEarlyAccess('_emwgpuCreateRenderBundleEncoder');
var _emwgpuCreateRenderPassEncoder = makeInvalidEarlyAccess('_emwgpuCreateRenderPassEncoder');
var _emwgpuCreateRenderPipeline = makeInvalidEarlyAccess('_emwgpuCreateRenderPipeline');
var _emwgpuCreateSampler = makeInvalidEarlyAccess('_emwgpuCreateSampler');
var _emwgpuCreateSurface = makeInvalidEarlyAccess('_emwgpuCreateSurface');
var _emwgpuCreateTexture = makeInvalidEarlyAccess('_emwgpuCreateTexture');
var _emwgpuCreateTextureView = makeInvalidEarlyAccess('_emwgpuCreateTextureView');
var _emwgpuCreateAdapter = makeInvalidEarlyAccess('_emwgpuCreateAdapter');
var _emwgpuImportBuffer = makeInvalidEarlyAccess('_emwgpuImportBuffer');
var _emwgpuCreateDevice = makeInvalidEarlyAccess('_emwgpuCreateDevice');
var _emwgpuCreateQueue = makeInvalidEarlyAccess('_emwgpuCreateQueue');
var _emwgpuCreateShaderModule = makeInvalidEarlyAccess('_emwgpuCreateShaderModule');
var _emwgpuOnCompilationInfoCompleted = makeInvalidEarlyAccess('_emwgpuOnCompilationInfoCompleted');
var _emwgpuOnCreateComputePipelineCompleted = makeInvalidEarlyAccess('_emwgpuOnCreateComputePipelineCompleted');
var _emwgpuOnCreateRenderPipelineCompleted = makeInvalidEarlyAccess('_emwgpuOnCreateRenderPipelineCompleted');
var _emwgpuOnDeviceLostCompleted = makeInvalidEarlyAccess('_emwgpuOnDeviceLostCompleted');
var _emwgpuOnMapAsyncCompleted = makeInvalidEarlyAccess('_emwgpuOnMapAsyncCompleted');
var _emwgpuOnPopErrorScopeCompleted = makeInvalidEarlyAccess('_emwgpuOnPopErrorScopeCompleted');
var _emwgpuOnRequestAdapterCompleted = makeInvalidEarlyAccess('_emwgpuOnRequestAdapterCompleted');
var _emwgpuOnRequestDeviceCompleted = makeInvalidEarlyAccess('_emwgpuOnRequestDeviceCompleted');
var _emwgpuOnWorkDoneCompleted = makeInvalidEarlyAccess('_emwgpuOnWorkDoneCompleted');
var _emwgpuOnUncapturedError = makeInvalidEarlyAccess('_emwgpuOnUncapturedError');
var _emscripten_stack_get_end = makeInvalidEarlyAccess('_emscripten_stack_get_end');
var _emscripten_stack_get_base = makeInvalidEarlyAccess('_emscripten_stack_get_base');
var _emscripten_builtin_memalign = makeInvalidEarlyAccess('_emscripten_builtin_memalign');
var _memalign = makeInvalidEarlyAccess('_memalign');
var ___trap = makeInvalidEarlyAccess('___trap');
var _emscripten_stack_init = makeInvalidEarlyAccess('_emscripten_stack_init');
var _emscripten_stack_get_free = makeInvalidEarlyAccess('_emscripten_stack_get_free');
var __emscripten_stack_restore = makeInvalidEarlyAccess('__emscripten_stack_restore');
var __emscripten_stack_alloc = makeInvalidEarlyAccess('__emscripten_stack_alloc');
var _emscripten_stack_get_current = makeInvalidEarlyAccess('_emscripten_stack_get_current');
var ___cxa_decrement_exception_refcount = makeInvalidEarlyAccess('___cxa_decrement_exception_refcount');
var ___cxa_increment_exception_refcount = makeInvalidEarlyAccess('___cxa_increment_exception_refcount');
var ___thrown_object_from_unwind_exception = makeInvalidEarlyAccess('___thrown_object_from_unwind_exception');
var ___get_exception_message = makeInvalidEarlyAccess('___get_exception_message');
var memory = makeInvalidEarlyAccess('memory');
var __indirect_function_table = makeInvalidEarlyAccess('__indirect_function_table');
var ___cpp_exception = makeInvalidEarlyAccess('___cpp_exception');
var wasmMemory = makeInvalidEarlyAccess('wasmMemory');
var wasmTable = makeInvalidEarlyAccess('wasmTable');

function assignWasmExports(wasmExports) {
  assert(typeof wasmExports['bicore_adetail_image'] != 'undefined', 'missing Wasm export: bicore_adetail_image');
  assert(typeof wasmExports['bicore_ggml_backend_graph_copy'] != 'undefined', 'missing Wasm export: bicore_ggml_backend_graph_copy');
  assert(typeof wasmExports['bicore_ggml_backend_graph_copy_free'] != 'undefined', 'missing Wasm export: bicore_ggml_backend_graph_copy_free');
  assert(typeof wasmExports['bicore_ggml_bf16_to_fp32'] != 'undefined', 'missing Wasm export: bicore_ggml_bf16_to_fp32');
  assert(typeof wasmExports['bicore_ggml_fp32_to_bf16'] != 'undefined', 'missing Wasm export: bicore_ggml_fp32_to_bf16');
  assert(typeof wasmExports['bicore_ggml_graph_plan'] != 'undefined', 'missing Wasm export: bicore_ggml_graph_plan');
  assert(typeof wasmExports['bicore_ggml_init'] != 'undefined', 'missing Wasm export: bicore_ggml_init');
  assert(typeof wasmExports['bicore_ggml_tallocr_new'] != 'undefined', 'missing Wasm export: bicore_ggml_tallocr_new');
  assert(typeof wasmExports['bicore_ggml_threadpool_params_default'] != 'undefined', 'missing Wasm export: bicore_ggml_threadpool_params_default');
  assert(typeof wasmExports['bicore_gguf_init_from_buffer'] != 'undefined', 'missing Wasm export: bicore_gguf_init_from_buffer');
  assert(typeof wasmExports['bicore_gguf_init_from_callback'] != 'undefined', 'missing Wasm export: bicore_gguf_init_from_callback');
  assert(typeof wasmExports['bicore_gguf_init_from_file'] != 'undefined', 'missing Wasm export: bicore_gguf_init_from_file');
  assert(typeof wasmExports['bicore_preprocess_canny'] != 'undefined', 'missing Wasm export: bicore_preprocess_canny');
  assert(typeof wasmExports['bicore_sd_get_preview_info'] != 'undefined', 'missing Wasm export: bicore_sd_get_preview_info');
  assert(typeof wasmExports['bicore_upscale'] != 'undefined', 'missing Wasm export: bicore_upscale');
  assert(typeof wasmExports['bicore_abi_version'] != 'undefined', 'missing Wasm export: bicore_abi_version');
  assert(typeof wasmExports['bicore_pointer_bytes'] != 'undefined', 'missing Wasm export: bicore_pointer_bytes');
  assert(typeof wasmExports['bicore_schema_hash'] != 'undefined', 'missing Wasm export: bicore_schema_hash');
  assert(typeof wasmExports['bicore_model_io_capabilities'] != 'undefined', 'missing Wasm export: bicore_model_io_capabilities');
  assert(typeof wasmExports['sdc_test_gguf_offset'] != 'undefined', 'missing Wasm export: sdc_test_gguf_offset');
  assert(typeof wasmExports['sdc_test_gguf_value'] != 'undefined', 'missing Wasm export: sdc_test_gguf_value');
  assert(typeof wasmExports['sdc_test_callbacks'] != 'undefined', 'missing Wasm export: sdc_test_callbacks');
  assert(typeof wasmExports['sdc_test_safetensors_offset'] != 'undefined', 'missing Wasm export: sdc_test_safetensors_offset');
  assert(typeof wasmExports['sdc_test_safetensors_value'] != 'undefined', 'missing Wasm export: sdc_test_safetensors_value');
  assert(typeof wasmExports['sdc_test_model_tensor_count'] != 'undefined', 'missing Wasm export: sdc_test_model_tensor_count');
  assert(typeof wasmExports['sdc_test_gguf_shape'] != 'undefined', 'missing Wasm export: sdc_test_gguf_shape');
  assert(typeof wasmExports['sdc_test_gguf_original_shape_values'] != 'undefined', 'missing Wasm export: sdc_test_gguf_original_shape_values');
  assert(typeof wasmExports['ggml_new_tensor_2d'] != 'undefined', 'missing Wasm export: ggml_new_tensor_2d');
  assert(typeof wasmExports['ggml_new_tensor_1d'] != 'undefined', 'missing Wasm export: ggml_new_tensor_1d');
  assert(typeof wasmExports['ggml_set_f32'] != 'undefined', 'missing Wasm export: ggml_set_f32');
  assert(typeof wasmExports['ggml_mul_mat'] != 'undefined', 'missing Wasm export: ggml_mul_mat');
  assert(typeof wasmExports['ggml_new_graph'] != 'undefined', 'missing Wasm export: ggml_new_graph');
  assert(typeof wasmExports['ggml_build_forward_expand'] != 'undefined', 'missing Wasm export: ggml_build_forward_expand');
  assert(typeof wasmExports['ggml_graph_compute_with_ctx'] != 'undefined', 'missing Wasm export: ggml_graph_compute_with_ctx');
  assert(typeof wasmExports['ggml_free'] != 'undefined', 'missing Wasm export: ggml_free');
  assert(typeof wasmExports['sdc_test_qwen_timestep'] != 'undefined', 'missing Wasm export: sdc_test_qwen_timestep');
  assert(typeof wasmExports['ggml_backend_cpu_init'] != 'undefined', 'missing Wasm export: ggml_backend_cpu_init');
  assert(typeof wasmExports['ggml_backend_init_by_name'] != 'undefined', 'missing Wasm export: ggml_backend_init_by_name');
  assert(typeof wasmExports['ggml_backend_free'] != 'undefined', 'missing Wasm export: ggml_backend_free');
  assert(typeof wasmExports['ggml_backend_is_cpu'] != 'undefined', 'missing Wasm export: ggml_backend_is_cpu');
  assert(typeof wasmExports['ggml_backend_cpu_set_n_threads'] != 'undefined', 'missing Wasm export: ggml_backend_cpu_set_n_threads');
  assert(typeof wasmExports['ggml_backend_alloc_ctx_tensors'] != 'undefined', 'missing Wasm export: ggml_backend_alloc_ctx_tensors');
  assert(typeof wasmExports['ggml_backend_buffer_set_usage'] != 'undefined', 'missing Wasm export: ggml_backend_buffer_set_usage');
  assert(typeof wasmExports['ggml_view_2d'] != 'undefined', 'missing Wasm export: ggml_view_2d');
  assert(typeof wasmExports['ggml_get_rows'] != 'undefined', 'missing Wasm export: ggml_get_rows');
  assert(typeof wasmExports['ggml_add'] != 'undefined', 'missing Wasm export: ggml_add');
  assert(typeof wasmExports['ggml_new_graph_custom'] != 'undefined', 'missing Wasm export: ggml_new_graph_custom');
  assert(typeof wasmExports['ggml_backend_supports_op'] != 'undefined', 'missing Wasm export: ggml_backend_supports_op');
  assert(typeof wasmExports['ggml_backend_buffer_free'] != 'undefined', 'missing Wasm export: ggml_backend_buffer_free');
  assert(typeof wasmExports['ggml_backend_tensor_set'] != 'undefined', 'missing Wasm export: ggml_backend_tensor_set');
  assert(typeof wasmExports['ggml_set_input'] != 'undefined', 'missing Wasm export: ggml_set_input');
  assert(typeof wasmExports['ggml_set_output'] != 'undefined', 'missing Wasm export: ggml_set_output');
  assert(typeof wasmExports['ggml_graph_n_nodes'] != 'undefined', 'missing Wasm export: ggml_graph_n_nodes');
  assert(typeof wasmExports['ggml_graph_node'] != 'undefined', 'missing Wasm export: ggml_graph_node');
  assert(typeof wasmExports['ggml_get_unary_op'] != 'undefined', 'missing Wasm export: ggml_get_unary_op');
  assert(typeof wasmExports['ggml_backend_sched_get_tensor_backend'] != 'undefined', 'missing Wasm export: ggml_backend_sched_get_tensor_backend');
  assert(typeof wasmExports['ggml_backend_buffer_get_type'] != 'undefined', 'missing Wasm export: ggml_backend_buffer_get_type');
  assert(typeof wasmExports['ggml_backend_supports_buft'] != 'undefined', 'missing Wasm export: ggml_backend_supports_buft');
  assert(typeof wasmExports['ggml_backend_sched_graph_compute'] != 'undefined', 'missing Wasm export: ggml_backend_sched_graph_compute');
  assert(typeof wasmExports['ggml_backend_graph_compute'] != 'undefined', 'missing Wasm export: ggml_backend_graph_compute');
  assert(typeof wasmExports['ggml_backend_tensor_get'] != 'undefined', 'missing Wasm export: ggml_backend_tensor_get');
  assert(typeof wasmExports['ggml_fp32_to_fp16'] != 'undefined', 'missing Wasm export: ggml_fp32_to_fp16');
  assert(typeof wasmExports['ggml_set_name'] != 'undefined', 'missing Wasm export: ggml_set_name');
  assert(typeof wasmExports['ggml_silu'] != 'undefined', 'missing Wasm export: ggml_silu');
  assert(typeof wasmExports['ggml_backend_buffer_get_size'] != 'undefined', 'missing Wasm export: ggml_backend_buffer_get_size');
  assert(typeof wasmExports['ggml_backend_buffer_get_usage'] != 'undefined', 'missing Wasm export: ggml_backend_buffer_get_usage');
  assert(typeof wasmExports['ggml_backend_sched_set_tensor_backend'] != 'undefined', 'missing Wasm export: ggml_backend_sched_set_tensor_backend');
  assert(typeof wasmExports['ggml_blck_size'] != 'undefined', 'missing Wasm export: ggml_blck_size');
  assert(typeof wasmExports['ggml_mul'] != 'undefined', 'missing Wasm export: ggml_mul');
  assert(typeof wasmExports['ggml_add_inplace'] != 'undefined', 'missing Wasm export: ggml_add_inplace');
  assert(typeof wasmExports['sdc_test_bf16_weights'] != 'undefined', 'missing Wasm export: sdc_test_bf16_weights');
  assert(typeof wasmExports['sd_ctx_params_init'] != 'undefined', 'missing Wasm export: sd_ctx_params_init');
  assert(typeof wasmExports['ggml_nbytes'] != 'undefined', 'missing Wasm export: ggml_nbytes');
  assert(typeof wasmExports['ggml_fp32_to_bf16_row'] != 'undefined', 'missing Wasm export: ggml_fp32_to_bf16_row');
  assert(typeof wasmExports['gguf_init_empty'] != 'undefined', 'missing Wasm export: gguf_init_empty');
  assert(typeof wasmExports['gguf_add_tensor'] != 'undefined', 'missing Wasm export: gguf_add_tensor');
  assert(typeof wasmExports['gguf_write_to_file'] != 'undefined', 'missing Wasm export: gguf_write_to_file');
  assert(typeof wasmExports['gguf_free'] != 'undefined', 'missing Wasm export: gguf_free');
  assert(typeof wasmExports['ggml_type_size'] != 'undefined', 'missing Wasm export: ggml_type_size');
  assert(typeof wasmExports['ggml_row_size'] != 'undefined', 'missing Wasm export: ggml_row_size');
  assert(typeof wasmExports['ggml_is_contiguous'] != 'undefined', 'missing Wasm export: ggml_is_contiguous');
  assert(typeof wasmExports['ggml_backend_get_device'] != 'undefined', 'missing Wasm export: ggml_backend_get_device');
  assert(typeof wasmExports['ggml_backend_dev_type'] != 'undefined', 'missing Wasm export: ggml_backend_dev_type');
  assert(typeof wasmExports['ggml_backend_buffer_is_host'] != 'undefined', 'missing Wasm export: ggml_backend_buffer_is_host');
  assert(typeof wasmExports['ggml_get_tensor'] != 'undefined', 'missing Wasm export: ggml_get_tensor');
  assert(typeof wasmExports['ggml_new_tensor'] != 'undefined', 'missing Wasm export: ggml_new_tensor');
  assert(typeof wasmExports['ggml_nelements'] != 'undefined', 'missing Wasm export: ggml_nelements');
  assert(typeof wasmExports['ggml_view_3d'] != 'undefined', 'missing Wasm export: ggml_view_3d');
  assert(typeof wasmExports['ggml_new_tensor_3d'] != 'undefined', 'missing Wasm export: ggml_new_tensor_3d');
  assert(typeof wasmExports['ggml_mul_mat_id'] != 'undefined', 'missing Wasm export: ggml_mul_mat_id');
  assert(typeof wasmExports['ggml_backend_synchronize'] != 'undefined', 'missing Wasm export: ggml_backend_synchronize');
  assert(typeof wasmExports['sdc_test_graph_walk'] != 'undefined', 'missing Wasm export: sdc_test_graph_walk');
  assert(typeof wasmExports['ggml_scale'] != 'undefined', 'missing Wasm export: ggml_scale');
  assert(typeof wasmExports['ggml_build_forward_select'] != 'undefined', 'missing Wasm export: ggml_build_forward_select');
  assert(typeof wasmExports['ggml_set_param'] != 'undefined', 'missing Wasm export: ggml_set_param');
  assert(typeof wasmExports['ggml_tensor_overhead'] != 'undefined', 'missing Wasm export: ggml_tensor_overhead');
  assert(typeof wasmExports['ggml_graph_overhead_custom'] != 'undefined', 'missing Wasm export: ggml_graph_overhead_custom');
  assert(typeof wasmExports['sdc_test_conv3d_bias'] != 'undefined', 'missing Wasm export: sdc_test_conv3d_bias');
  assert(typeof wasmExports['ggml_new_tensor_4d'] != 'undefined', 'missing Wasm export: ggml_new_tensor_4d');
  assert(typeof wasmExports['sdc_test_webgpu_performance'] != 'undefined', 'missing Wasm export: sdc_test_webgpu_performance');
  assert(typeof wasmExports['ggml_reshape_1d'] != 'undefined', 'missing Wasm export: ggml_reshape_1d');
  assert(typeof wasmExports['ggml_concat'] != 'undefined', 'missing Wasm export: ggml_concat');
  assert(typeof wasmExports['ggml_scale_bias'] != 'undefined', 'missing Wasm export: ggml_scale_bias');
  assert(typeof wasmExports['ggml_set_inplace'] != 'undefined', 'missing Wasm export: ggml_set_inplace');
  assert(typeof wasmExports['ggml_soft_max_ext_inplace'] != 'undefined', 'missing Wasm export: ggml_soft_max_ext_inplace');
  assert(typeof wasmExports['ggml_soft_max_ext'] != 'undefined', 'missing Wasm export: ggml_soft_max_ext');
  assert(typeof wasmExports['ggml_soft_max_add_sinks'] != 'undefined', 'missing Wasm export: ggml_soft_max_add_sinks');
  assert(typeof wasmExports['ggml_permute'] != 'undefined', 'missing Wasm export: ggml_permute');
  assert(typeof wasmExports['ggml_cont'] != 'undefined', 'missing Wasm export: ggml_cont');
  assert(typeof wasmExports['ggml_norm_inplace'] != 'undefined', 'missing Wasm export: ggml_norm_inplace');
  assert(typeof wasmExports['ggml_norm'] != 'undefined', 'missing Wasm export: ggml_norm');
  assert(typeof wasmExports['ggml_rms_norm_inplace'] != 'undefined', 'missing Wasm export: ggml_rms_norm_inplace');
  assert(typeof wasmExports['ggml_rms_norm'] != 'undefined', 'missing Wasm export: ggml_rms_norm');
  assert(typeof wasmExports['ggml_gallocr_free'] != 'undefined', 'missing Wasm export: ggml_gallocr_free');
  assert(typeof wasmExports['ggml_backend_get_default_buffer_type'] != 'undefined', 'missing Wasm export: ggml_backend_get_default_buffer_type');
  assert(typeof wasmExports['ggml_gallocr_new'] != 'undefined', 'missing Wasm export: ggml_gallocr_new');
  assert(typeof wasmExports['ggml_gallocr_alloc_graph'] != 'undefined', 'missing Wasm export: ggml_gallocr_alloc_graph');
  assert(typeof wasmExports['ggml_tanh'] != 'undefined', 'missing Wasm export: ggml_tanh');
  assert(typeof wasmExports['ggml_is_contiguous_1'] != 'undefined', 'missing Wasm export: ggml_is_contiguous_1');
  assert(typeof wasmExports['ggml_are_same_shape'] != 'undefined', 'missing Wasm export: ggml_are_same_shape');
  assert(typeof wasmExports['ggml_swiglu_split'] != 'undefined', 'missing Wasm export: ggml_swiglu_split');
  assert(typeof wasmExports['ggml_swiglu'] != 'undefined', 'missing Wasm export: ggml_swiglu');
  assert(typeof wasmExports['ggml_backend_dev_backend_reg'] != 'undefined', 'missing Wasm export: ggml_backend_dev_backend_reg');
  assert(typeof wasmExports['ggml_backend_reg_dev_count'] != 'undefined', 'missing Wasm export: ggml_backend_reg_dev_count');
  assert(typeof wasmExports['ggml_backend_reg_dev_get'] != 'undefined', 'missing Wasm export: ggml_backend_reg_dev_get');
  assert(typeof wasmExports['ggml_reshape_4d'] != 'undefined', 'missing Wasm export: ggml_reshape_4d');
  assert(typeof wasmExports['ggml_repeat'] != 'undefined', 'missing Wasm export: ggml_repeat');
  assert(typeof wasmExports['ggml_reshape_3d'] != 'undefined', 'missing Wasm export: ggml_reshape_3d');
  assert(typeof wasmExports['convert_with_components'] != 'undefined', 'missing Wasm export: convert_with_components');
  assert(typeof wasmExports['convert'] != 'undefined', 'missing Wasm export: convert');
  assert(typeof wasmExports['ggml_backend_sched_free'] != 'undefined', 'missing Wasm export: ggml_backend_sched_free');
  assert(typeof wasmExports['ggml_backend_sched_synchronize'] != 'undefined', 'missing Wasm export: ggml_backend_sched_synchronize');
  assert(typeof wasmExports['ggml_backend_name'] != 'undefined', 'missing Wasm export: ggml_backend_name');
  assert(typeof wasmExports['ggml_backend_sched_new'] != 'undefined', 'missing Wasm export: ggml_backend_sched_new');
  assert(typeof wasmExports['ggml_backend_dev_host_buffer_type'] != 'undefined', 'missing Wasm export: ggml_backend_dev_host_buffer_type');
  assert(typeof wasmExports['ggml_backend_sched_get_buffer_size'] != 'undefined', 'missing Wasm export: ggml_backend_sched_get_buffer_size');
  assert(typeof wasmExports['ggml_backend_reg_name'] != 'undefined', 'missing Wasm export: ggml_backend_reg_name');
  assert(typeof wasmExports['ggml_backend_buft_get_device'] != 'undefined', 'missing Wasm export: ggml_backend_buft_get_device');
  assert(typeof wasmExports['ggml_backend_sched_reset'] != 'undefined', 'missing Wasm export: ggml_backend_sched_reset');
  assert(typeof wasmExports['ggml_backend_sched_alloc_graph'] != 'undefined', 'missing Wasm export: ggml_backend_sched_alloc_graph');
  assert(typeof wasmExports['ggml_get_glu_op'] != 'undefined', 'missing Wasm export: ggml_get_glu_op');
  assert(typeof wasmExports['ggml_backend_sched_reserve_size'] != 'undefined', 'missing Wasm export: ggml_backend_sched_reserve_size');
  assert(typeof wasmExports['ggml_backend_alloc_buffer'] != 'undefined', 'missing Wasm export: ggml_backend_alloc_buffer');
  assert(typeof wasmExports['ggml_dup_tensor'] != 'undefined', 'missing Wasm export: ggml_dup_tensor');
  assert(typeof wasmExports['ggml_op_name'] != 'undefined', 'missing Wasm export: ggml_op_name');
  assert(typeof wasmExports['ggml_graph_clear'] != 'undefined', 'missing Wasm export: ggml_graph_clear');
  assert(typeof wasmExports['ggml_graph_add_node'] != 'undefined', 'missing Wasm export: ggml_graph_add_node');
  assert(typeof wasmExports['ggml_backend_graph_compute_async'] != 'undefined', 'missing Wasm export: ggml_backend_graph_compute_async');
  assert(typeof wasmExports['ggml_backend_dev_buffer_from_host_ptr'] != 'undefined', 'missing Wasm export: ggml_backend_dev_buffer_from_host_ptr');
  assert(typeof wasmExports['ggml_view_4d'] != 'undefined', 'missing Wasm export: ggml_view_4d');
  assert(typeof wasmExports['ggml_swiglu_swapped'] != 'undefined', 'missing Wasm export: ggml_swiglu_swapped');
  assert(typeof wasmExports['ggml_sigmoid'] != 'undefined', 'missing Wasm export: ggml_sigmoid');
  assert(typeof wasmExports['ggml_scale_inplace'] != 'undefined', 'missing Wasm export: ggml_scale_inplace');
  assert(typeof wasmExports['ggml_gelu_inplace'] != 'undefined', 'missing Wasm export: ggml_gelu_inplace');
  assert(typeof wasmExports['ggml_gelu'] != 'undefined', 'missing Wasm export: ggml_gelu');
  assert(typeof wasmExports['ggml_gelu_quick_inplace'] != 'undefined', 'missing Wasm export: ggml_gelu_quick_inplace');
  assert(typeof wasmExports['ggml_gelu_quick'] != 'undefined', 'missing Wasm export: ggml_gelu_quick');
  assert(typeof wasmExports['ggml_reshape_2d'] != 'undefined', 'missing Wasm export: ggml_reshape_2d');
  assert(typeof wasmExports['ggml_prec_set_acc'] != 'undefined', 'missing Wasm export: ggml_prec_set_acc');
  assert(typeof wasmExports['ggml_pad_ext_circular'] != 'undefined', 'missing Wasm export: ggml_pad_ext_circular');
  assert(typeof wasmExports['ggml_pad_ext'] != 'undefined', 'missing Wasm export: ggml_pad_ext');
  assert(typeof wasmExports['ggml_roll'] != 'undefined', 'missing Wasm export: ggml_roll');
  assert(typeof wasmExports['ggml_is_vector'] != 'undefined', 'missing Wasm export: ggml_is_vector');
  assert(typeof wasmExports['ggml_cast'] != 'undefined', 'missing Wasm export: ggml_cast');
  assert(typeof wasmExports['ggml_conv_1d'] != 'undefined', 'missing Wasm export: ggml_conv_1d');
  assert(typeof wasmExports['ggml_im2col'] != 'undefined', 'missing Wasm export: ggml_im2col');
  assert(typeof wasmExports['ggml_n_dims'] != 'undefined', 'missing Wasm export: ggml_n_dims');
  assert(typeof wasmExports['ggml_conv_2d_direct'] != 'undefined', 'missing Wasm export: ggml_conv_2d_direct');
  assert(typeof wasmExports['ggml_conv_2d'] != 'undefined', 'missing Wasm export: ggml_conv_2d');
  assert(typeof wasmExports['ggml_conv_3d_direct'] != 'undefined', 'missing Wasm export: ggml_conv_3d_direct');
  assert(typeof wasmExports['ggml_im2col_3d'] != 'undefined', 'missing Wasm export: ggml_im2col_3d');
  assert(typeof wasmExports['ggml_conv_3d'] != 'undefined', 'missing Wasm export: ggml_conv_3d');
  assert(typeof wasmExports['ggml_repeat_4d'] != 'undefined', 'missing Wasm export: ggml_repeat_4d');
  assert(typeof wasmExports['ggml_is_transposed'] != 'undefined', 'missing Wasm export: ggml_is_transposed');
  assert(typeof wasmExports['ggml_reshape'] != 'undefined', 'missing Wasm export: ggml_reshape');
  assert(typeof wasmExports['ggml_pad'] != 'undefined', 'missing Wasm export: ggml_pad');
  assert(typeof wasmExports['ggml_flash_attn_ext'] != 'undefined', 'missing Wasm export: ggml_flash_attn_ext');
  assert(typeof wasmExports['ggml_flash_attn_ext_add_sinks'] != 'undefined', 'missing Wasm export: ggml_flash_attn_ext_add_sinks');
  assert(typeof wasmExports['ggml_soft_max'] != 'undefined', 'missing Wasm export: ggml_soft_max');
  assert(typeof wasmExports['ggml_soft_max_inplace'] != 'undefined', 'missing Wasm export: ggml_soft_max_inplace');
  assert(typeof wasmExports['ggml_mul_inplace'] != 'undefined', 'missing Wasm export: ggml_mul_inplace');
  assert(typeof wasmExports['ggml_group_norm'] != 'undefined', 'missing Wasm export: ggml_group_norm');
  assert(typeof wasmExports['ggml_timestep_embedding'] != 'undefined', 'missing Wasm export: ggml_timestep_embedding');
  assert(typeof wasmExports['ggml_sub'] != 'undefined', 'missing Wasm export: ggml_sub');
  assert(typeof wasmExports['ggml_custom_4d'] != 'undefined', 'missing Wasm export: ggml_custom_4d');
  assert(typeof wasmExports['ggml_conv_2d_dw_direct'] != 'undefined', 'missing Wasm export: ggml_conv_2d_dw_direct');
  assert(typeof wasmExports['ggml_conv_2d_dw'] != 'undefined', 'missing Wasm export: ggml_conv_2d_dw');
  assert(typeof wasmExports['ggml_view_1d'] != 'undefined', 'missing Wasm export: ggml_view_1d');
  assert(typeof wasmExports['sd_add_rpc_servers'] != 'undefined', 'missing Wasm export: sd_add_rpc_servers');
  assert(typeof wasmExports['ggml_unravel_index'] != 'undefined', 'missing Wasm export: ggml_unravel_index');
  assert(typeof wasmExports['ggml_backend_reg_by_name'] != 'undefined', 'missing Wasm export: ggml_backend_reg_by_name');
  assert(typeof wasmExports['ggml_backend_load_all'] != 'undefined', 'missing Wasm export: ggml_backend_load_all');
  assert(typeof wasmExports['ggml_backend_reg_get_proc_address'] != 'undefined', 'missing Wasm export: ggml_backend_reg_get_proc_address');
  assert(typeof wasmExports['ggml_backend_register'] != 'undefined', 'missing Wasm export: ggml_backend_register');
  assert(typeof wasmExports['ggml_backend_dev_name'] != 'undefined', 'missing Wasm export: ggml_backend_dev_name');
  assert(typeof wasmExports['ggml_backend_dev_count'] != 'undefined', 'missing Wasm export: ggml_backend_dev_count');
  assert(typeof wasmExports['ggml_backend_dev_get'] != 'undefined', 'missing Wasm export: ggml_backend_dev_get');
  assert(typeof wasmExports['ggml_backend_dev_by_type'] != 'undefined', 'missing Wasm export: ggml_backend_dev_by_type');
  assert(typeof wasmExports['ggml_backend_init_by_type'] != 'undefined', 'missing Wasm export: ggml_backend_init_by_type');
  assert(typeof wasmExports['sd_get_system_info'] != 'undefined', 'missing Wasm export: sd_get_system_info');
  assert(typeof wasmExports['ggml_backend_dev_get_props'] != 'undefined', 'missing Wasm export: ggml_backend_dev_get_props');
  assert(typeof wasmExports['ggml_backend_init_best'] != 'undefined', 'missing Wasm export: ggml_backend_init_best');
  assert(typeof wasmExports['ggml_backend_dev_init'] != 'undefined', 'missing Wasm export: ggml_backend_dev_init');
  assert(typeof wasmExports['ggml_backend_tensor_get_async'] != 'undefined', 'missing Wasm export: ggml_backend_tensor_get_async');
  assert(typeof wasmExports['ggml_fp16_to_fp32'] != 'undefined', 'missing Wasm export: ggml_fp16_to_fp32');
  assert(typeof wasmExports['ggml_backend_dev_memory'] != 'undefined', 'missing Wasm export: ggml_backend_dev_memory');
  assert(typeof wasmExports['ggml_gallocr_reserve_n_size'] != 'undefined', 'missing Wasm export: ggml_gallocr_reserve_n_size');
  assert(typeof wasmExports['ggml_time_ms'] != 'undefined', 'missing Wasm export: ggml_time_ms');
  assert(typeof wasmExports['ggml_backend_tensor_copy_async'] != 'undefined', 'missing Wasm export: ggml_backend_tensor_copy_async');
  assert(typeof wasmExports['ggml_backend_tensor_copy'] != 'undefined', 'missing Wasm export: ggml_backend_tensor_copy');
  assert(typeof wasmExports['ggml_backend_buft_get_alloc_size'] != 'undefined', 'missing Wasm export: ggml_backend_buft_get_alloc_size');
  assert(typeof wasmExports['ggml_backend_buft_get_alignment'] != 'undefined', 'missing Wasm export: ggml_backend_buft_get_alignment');
  assert(typeof wasmExports['sd_get_num_physical_cores'] != 'undefined', 'missing Wasm export: sd_get_num_physical_cores');
  assert(typeof wasmExports['sd_type_name'] != 'undefined', 'missing Wasm export: sd_type_name');
  assert(typeof wasmExports['fflush'] != 'undefined', 'missing Wasm export: fflush');
  assert(typeof wasmExports['sd_set_graph_diagnostics'] != 'undefined', 'missing Wasm export: sd_set_graph_diagnostics');
  assert(typeof wasmExports['sd_set_log_callback'] != 'undefined', 'missing Wasm export: sd_set_log_callback');
  assert(typeof wasmExports['sd_set_progress_callback'] != 'undefined', 'missing Wasm export: sd_set_progress_callback');
  assert(typeof wasmExports['sd_set_preview_callback'] != 'undefined', 'missing Wasm export: sd_set_preview_callback');
  assert(typeof wasmExports['sd_set_backend_eval_callback'] != 'undefined', 'missing Wasm export: sd_set_backend_eval_callback');
  assert(typeof wasmExports['malloc'] != 'undefined', 'missing Wasm export: malloc');
  assert(typeof wasmExports['free'] != 'undefined', 'missing Wasm export: free');
  assert(typeof wasmExports['sd_list_devices'] != 'undefined', 'missing Wasm export: sd_list_devices');
  assert(typeof wasmExports['ggml_backend_dev_description'] != 'undefined', 'missing Wasm export: ggml_backend_dev_description');
  assert(typeof wasmExports['new_adetailer_ctx'] != 'undefined', 'missing Wasm export: new_adetailer_ctx');
  assert(typeof wasmExports['free_adetailer_ctx'] != 'undefined', 'missing Wasm export: free_adetailer_ctx');
  assert(typeof wasmExports['ggml_graph_overhead'] != 'undefined', 'missing Wasm export: ggml_graph_overhead');
  assert(typeof wasmExports['ggml_get_first_tensor'] != 'undefined', 'missing Wasm export: ggml_get_first_tensor');
  assert(typeof wasmExports['ggml_get_next_tensor'] != 'undefined', 'missing Wasm export: ggml_get_next_tensor');
  assert(typeof wasmExports['ggml_backend_buft_get_max_size'] != 'undefined', 'missing Wasm export: ggml_backend_buft_get_max_size');
  assert(typeof wasmExports['ggml_type_name'] != 'undefined', 'missing Wasm export: ggml_type_name');
  assert(typeof wasmExports['ggml_get_name'] != 'undefined', 'missing Wasm export: ggml_get_name');
  assert(typeof wasmExports['ggml_backend_sched_set_eval_callback'] != 'undefined', 'missing Wasm export: ggml_backend_sched_set_eval_callback');
  assert(typeof wasmExports['ggml_backend_sched_graph_compute_async'] != 'undefined', 'missing Wasm export: ggml_backend_sched_graph_compute_async');
  assert(typeof wasmExports['ggml_status_to_string'] != 'undefined', 'missing Wasm export: ggml_status_to_string');
  assert(typeof wasmExports['str_to_sample_method'] != 'undefined', 'missing Wasm export: str_to_sample_method');
  assert(typeof wasmExports['str_to_scheduler'] != 'undefined', 'missing Wasm export: str_to_scheduler');
  assert(typeof wasmExports['generate_image'] != 'undefined', 'missing Wasm export: generate_image');
  assert(typeof wasmExports['free_sd_image_generation_result'] != 'undefined', 'missing Wasm export: free_sd_image_generation_result');
  assert(typeof wasmExports['ggml_upscale'] != 'undefined', 'missing Wasm export: ggml_upscale');
  assert(typeof wasmExports['ggml_silu_inplace'] != 'undefined', 'missing Wasm export: ggml_silu_inplace');
  assert(typeof wasmExports['ggml_pool_2d'] != 'undefined', 'missing Wasm export: ggml_pool_2d');
  assert(typeof wasmExports['sd_control_type_name'] != 'undefined', 'missing Wasm export: sd_control_type_name');
  assert(typeof wasmExports['sd_sample_method_name'] != 'undefined', 'missing Wasm export: sd_sample_method_name');
  assert(typeof wasmExports['sd_scheduler_name'] != 'undefined', 'missing Wasm export: sd_scheduler_name');
  assert(typeof wasmExports['sd_img_gen_params_init'] != 'undefined', 'missing Wasm export: sd_img_gen_params_init');
  assert(typeof wasmExports['free_sd_images'] != 'undefined', 'missing Wasm export: free_sd_images');
  assert(typeof wasmExports['free_sd_video_generation_result'] != 'undefined', 'missing Wasm export: free_sd_video_generation_result');
  assert(typeof wasmExports['free_sd_audio'] != 'undefined', 'missing Wasm export: free_sd_audio');
  assert(typeof wasmExports['sd_hires_upscaler_name'] != 'undefined', 'missing Wasm export: sd_hires_upscaler_name');
  assert(typeof wasmExports['ggml_get_type_traits'] != 'undefined', 'missing Wasm export: ggml_get_type_traits');
  assert(typeof wasmExports['gguf_write_to_file_ptr'] != 'undefined', 'missing Wasm export: gguf_write_to_file_ptr');
  assert(typeof wasmExports['gguf_get_meta_size'] != 'undefined', 'missing Wasm export: gguf_get_meta_size');
  assert(typeof wasmExports['gguf_get_tensor_offset'] != 'undefined', 'missing Wasm export: gguf_get_tensor_offset');
  assert(typeof wasmExports['ggml_fp32_to_fp16_row'] != 'undefined', 'missing Wasm export: ggml_fp32_to_fp16_row');
  assert(typeof wasmExports['ggml_quantize_chunk'] != 'undefined', 'missing Wasm export: ggml_quantize_chunk');
  assert(typeof wasmExports['ggml_fp16_to_fp32_row'] != 'undefined', 'missing Wasm export: ggml_fp16_to_fp32_row');
  assert(typeof wasmExports['ggml_is_quantized'] != 'undefined', 'missing Wasm export: ggml_is_quantized');
  assert(typeof wasmExports['ggml_backend_cpu_buffer_from_ptr'] != 'undefined', 'missing Wasm export: ggml_backend_cpu_buffer_from_ptr');
  assert(typeof wasmExports['ggml_backend_buffer_get_base'] != 'undefined', 'missing Wasm export: ggml_backend_buffer_get_base');
  assert(typeof wasmExports['ggml_bf16_to_fp32_row'] != 'undefined', 'missing Wasm export: ggml_bf16_to_fp32_row');
  assert(typeof wasmExports['ggml_backend_get_alignment'] != 'undefined', 'missing Wasm export: ggml_backend_get_alignment');
  assert(typeof wasmExports['ggml_backend_buft_alloc_buffer'] != 'undefined', 'missing Wasm export: ggml_backend_buft_alloc_buffer');
  assert(typeof wasmExports['ggml_backend_dev_supports_op'] != 'undefined', 'missing Wasm export: ggml_backend_dev_supports_op');
  assert(typeof wasmExports['ggml_backend_buft_is_host'] != 'undefined', 'missing Wasm export: ggml_backend_buft_is_host');
  assert(typeof wasmExports['ggml_backend_buft_name'] != 'undefined', 'missing Wasm export: ggml_backend_buft_name');
  assert(typeof wasmExports['ggml_backend_alloc_ctx_tensors_from_buft'] != 'undefined', 'missing Wasm export: ggml_backend_alloc_ctx_tensors_from_buft');
  assert(typeof wasmExports['ggml_backend_dev_buffer_type'] != 'undefined', 'missing Wasm export: ggml_backend_dev_buffer_type');
  assert(typeof wasmExports['ggml_backend_buffer_get_alignment'] != 'undefined', 'missing Wasm export: ggml_backend_buffer_get_alignment');
  assert(typeof wasmExports['ggml_backend_buffer_get_alloc_size'] != 'undefined', 'missing Wasm export: ggml_backend_buffer_get_alloc_size');
  assert(typeof wasmExports['ggml_backend_tensor_alloc'] != 'undefined', 'missing Wasm export: ggml_backend_tensor_alloc');
  assert(typeof wasmExports['ggml_cpy'] != 'undefined', 'missing Wasm export: ggml_cpy');
  assert(typeof wasmExports['ggml_transpose'] != 'undefined', 'missing Wasm export: ggml_transpose');
  assert(typeof wasmExports['ggml_interpolate'] != 'undefined', 'missing Wasm export: ggml_interpolate');
  assert(typeof wasmExports['ggml_backend_event_synchronize'] != 'undefined', 'missing Wasm export: ggml_backend_event_synchronize');
  assert(typeof wasmExports['ggml_backend_event_free'] != 'undefined', 'missing Wasm export: ggml_backend_event_free');
  assert(typeof wasmExports['ggml_backend_tensor_set_async'] != 'undefined', 'missing Wasm export: ggml_backend_tensor_set_async');
  assert(typeof wasmExports['ggml_backend_event_new'] != 'undefined', 'missing Wasm export: ggml_backend_event_new');
  assert(typeof wasmExports['ggml_backend_event_record'] != 'undefined', 'missing Wasm export: ggml_backend_event_record');
  assert(typeof wasmExports['ggml_softplus'] != 'undefined', 'missing Wasm export: ggml_softplus');
  assert(typeof wasmExports['ggml_exp'] != 'undefined', 'missing Wasm export: ggml_exp');
  assert(typeof wasmExports['ggml_neg'] != 'undefined', 'missing Wasm export: ggml_neg');
  assert(typeof wasmExports['ggml_gated_delta_net'] != 'undefined', 'missing Wasm export: ggml_gated_delta_net');
  assert(typeof wasmExports['ggml_div'] != 'undefined', 'missing Wasm export: ggml_div');
  assert(typeof wasmExports['ggml_geglu_split'] != 'undefined', 'missing Wasm export: ggml_geglu_split');
  assert(typeof wasmExports['ggml_gelu_erf'] != 'undefined', 'missing Wasm export: ggml_gelu_erf');
  assert(typeof wasmExports['ggml_rope_ext'] != 'undefined', 'missing Wasm export: ggml_rope_ext');
  assert(typeof wasmExports['ggml_rope_multi'] != 'undefined', 'missing Wasm export: ggml_rope_multi');
  assert(typeof wasmExports['ggml_argsort_top_k'] != 'undefined', 'missing Wasm export: ggml_argsort_top_k');
  assert(typeof wasmExports['ggml_add_id'] != 'undefined', 'missing Wasm export: ggml_add_id');
  assert(typeof wasmExports['ggml_swiglu_oai'] != 'undefined', 'missing Wasm export: ggml_swiglu_oai');
  assert(typeof wasmExports['ggml_sum_rows'] != 'undefined', 'missing Wasm export: ggml_sum_rows');
  assert(typeof wasmExports['ggml_step'] != 'undefined', 'missing Wasm export: ggml_step');
  assert(typeof wasmExports['ggml_element_size'] != 'undefined', 'missing Wasm export: ggml_element_size');
  assert(typeof wasmExports['ggml_l2_norm'] != 'undefined', 'missing Wasm export: ggml_l2_norm');
  assert(typeof wasmExports['ggml_geglu_swapped'] != 'undefined', 'missing Wasm export: ggml_geglu_swapped');
  assert(typeof wasmExports['ggml_cos'] != 'undefined', 'missing Wasm export: ggml_cos');
  assert(typeof wasmExports['ggml_sin'] != 'undefined', 'missing Wasm export: ggml_sin');
  assert(typeof wasmExports['ggml_sum'] != 'undefined', 'missing Wasm export: ggml_sum');
  assert(typeof wasmExports['ggml_gelu_erf_inplace'] != 'undefined', 'missing Wasm export: ggml_gelu_erf_inplace');
  assert(typeof wasmExports['ggml_sqrt'] != 'undefined', 'missing Wasm export: ggml_sqrt');
  assert(typeof wasmExports['ggml_clamp'] != 'undefined', 'missing Wasm export: ggml_clamp');
  assert(typeof wasmExports['str_to_sd_type'] != 'undefined', 'missing Wasm export: str_to_sd_type');
  assert(typeof wasmExports['ggml_argmax'] != 'undefined', 'missing Wasm export: ggml_argmax');
  assert(typeof wasmExports['ggml_arange'] != 'undefined', 'missing Wasm export: ggml_arange');
  assert(typeof wasmExports['ggml_tanh_inplace'] != 'undefined', 'missing Wasm export: ggml_tanh_inplace');
  assert(typeof wasmExports['ggml_relu_inplace'] != 'undefined', 'missing Wasm export: ggml_relu_inplace');
  assert(typeof wasmExports['ggml_mean'] != 'undefined', 'missing Wasm export: ggml_mean');
  assert(typeof wasmExports['ggml_set_rows'] != 'undefined', 'missing Wasm export: ggml_set_rows');
  assert(typeof wasmExports['ggml_conv_transpose_1d'] != 'undefined', 'missing Wasm export: ggml_conv_transpose_1d');
  assert(typeof wasmExports['ggml_diag_mask_inf'] != 'undefined', 'missing Wasm export: ggml_diag_mask_inf');
  assert(typeof wasmExports['ggml_conv_1d_dw'] != 'undefined', 'missing Wasm export: ggml_conv_1d_dw');
  assert(typeof wasmExports['ggml_sqr'] != 'undefined', 'missing Wasm export: ggml_sqr');
  assert(typeof wasmExports['ggml_log'] != 'undefined', 'missing Wasm export: ggml_log');
  assert(typeof wasmExports['ggml_log_set'] != 'undefined', 'missing Wasm export: ggml_log_set');
  assert(typeof wasmExports['ggml_time_us'] != 'undefined', 'missing Wasm export: ggml_time_us');
  assert(typeof wasmExports['sd_video_upscaler_ctx_params_init'] != 'undefined', 'missing Wasm export: sd_video_upscaler_ctx_params_init');
  assert(typeof wasmExports['sd_video_upscale_params_init'] != 'undefined', 'missing Wasm export: sd_video_upscale_params_init');
  assert(typeof wasmExports['new_video_upscaler_ctx'] != 'undefined', 'missing Wasm export: new_video_upscaler_ctx');
  assert(typeof wasmExports['upscale_video'] != 'undefined', 'missing Wasm export: upscale_video');
  assert(typeof wasmExports['free_video_upscaler_ctx'] != 'undefined', 'missing Wasm export: free_video_upscaler_ctx');
  assert(typeof wasmExports['load_imatrix'] != 'undefined', 'missing Wasm export: load_imatrix');
  assert(typeof wasmExports['save_imatrix'] != 'undefined', 'missing Wasm export: save_imatrix');
  assert(typeof wasmExports['enable_imatrix_collection'] != 'undefined', 'missing Wasm export: enable_imatrix_collection');
  assert(typeof wasmExports['disable_imatrix_collection'] != 'undefined', 'missing Wasm export: disable_imatrix_collection');
  assert(typeof wasmExports['sd_rng_type_name'] != 'undefined', 'missing Wasm export: sd_rng_type_name');
  assert(typeof wasmExports['str_to_rng_type'] != 'undefined', 'missing Wasm export: str_to_rng_type');
  assert(typeof wasmExports['sd_prediction_name'] != 'undefined', 'missing Wasm export: sd_prediction_name');
  assert(typeof wasmExports['str_to_prediction'] != 'undefined', 'missing Wasm export: str_to_prediction');
  assert(typeof wasmExports['sd_preview_name'] != 'undefined', 'missing Wasm export: sd_preview_name');
  assert(typeof wasmExports['str_to_preview'] != 'undefined', 'missing Wasm export: str_to_preview');
  assert(typeof wasmExports['sd_lora_apply_mode_name'] != 'undefined', 'missing Wasm export: sd_lora_apply_mode_name');
  assert(typeof wasmExports['str_to_lora_apply_mode'] != 'undefined', 'missing Wasm export: str_to_lora_apply_mode');
  assert(typeof wasmExports['str_to_sd_hires_upscaler'] != 'undefined', 'missing Wasm export: str_to_sd_hires_upscaler');
  assert(typeof wasmExports['str_to_sd_control_type'] != 'undefined', 'missing Wasm export: str_to_sd_control_type');
  assert(typeof wasmExports['sd_cache_params_init'] != 'undefined', 'missing Wasm export: sd_cache_params_init');
  assert(typeof wasmExports['sd_hires_params_init'] != 'undefined', 'missing Wasm export: sd_hires_params_init');
  assert(typeof wasmExports['sd_browser_bf16_retention_version'] != 'undefined', 'missing Wasm export: sd_browser_bf16_retention_version');
  assert(typeof wasmExports['sd_ctx_params_to_str'] != 'undefined', 'missing Wasm export: sd_ctx_params_to_str');
  assert(typeof wasmExports['sd_sample_params_init'] != 'undefined', 'missing Wasm export: sd_sample_params_init');
  assert(typeof wasmExports['sd_sample_params_to_str'] != 'undefined', 'missing Wasm export: sd_sample_params_to_str');
  assert(typeof wasmExports['sd_img_gen_params_to_str'] != 'undefined', 'missing Wasm export: sd_img_gen_params_to_str');
  assert(typeof wasmExports['sd_vid_gen_params_init'] != 'undefined', 'missing Wasm export: sd_vid_gen_params_init');
  assert(typeof wasmExports['sd_set_generation_progress_callback'] != 'undefined', 'missing Wasm export: sd_set_generation_progress_callback');
  assert(typeof wasmExports['new_sd_ctx'] != 'undefined', 'missing Wasm export: new_sd_ctx');
  assert(typeof wasmExports['free_sd_ctx'] != 'undefined', 'missing Wasm export: free_sd_ctx');
  assert(typeof wasmExports['sd_cancel_generation'] != 'undefined', 'missing Wasm export: sd_cancel_generation');
  assert(typeof wasmExports['sd_ctx_get_runtime_info'] != 'undefined', 'missing Wasm export: sd_ctx_get_runtime_info');
  assert(typeof wasmExports['sd_ctx_get_memory_info'] != 'undefined', 'missing Wasm export: sd_ctx_get_memory_info');
  assert(typeof wasmExports['sd_ctx_get_params'] != 'undefined', 'missing Wasm export: sd_ctx_get_params');
  assert(typeof wasmExports['sd_ctx_supports_image_generation'] != 'undefined', 'missing Wasm export: sd_ctx_supports_image_generation');
  assert(typeof wasmExports['sd_ctx_supports_video_generation'] != 'undefined', 'missing Wasm export: sd_ctx_supports_video_generation');
  assert(typeof wasmExports['sd_ctx_load_control_net'] != 'undefined', 'missing Wasm export: sd_ctx_load_control_net');
  assert(typeof wasmExports['sd_ctx_unload_control_net'] != 'undefined', 'missing Wasm export: sd_ctx_unload_control_net');
  assert(typeof wasmExports['sd_ctx_has_control_net'] != 'undefined', 'missing Wasm export: sd_ctx_has_control_net');
  assert(typeof wasmExports['sd_get_model_version_name'] != 'undefined', 'missing Wasm export: sd_get_model_version_name');
  assert(typeof wasmExports['sd_get_default_sample_method'] != 'undefined', 'missing Wasm export: sd_get_default_sample_method');
  assert(typeof wasmExports['sd_get_default_scheduler'] != 'undefined', 'missing Wasm export: sd_get_default_scheduler');
  assert(typeof wasmExports['ggml_leaky_relu'] != 'undefined', 'missing Wasm export: ggml_leaky_relu');
  assert(typeof wasmExports['generate_video'] != 'undefined', 'missing Wasm export: generate_video');
  assert(typeof wasmExports['new_upscaler_ctx'] != 'undefined', 'missing Wasm export: new_upscaler_ctx');
  assert(typeof wasmExports['get_upscale_factor'] != 'undefined', 'missing Wasm export: get_upscale_factor');
  assert(typeof wasmExports['get_upscaler_model_scale'] != 'undefined', 'missing Wasm export: get_upscaler_model_scale');
  assert(typeof wasmExports['free_upscaler_ctx'] != 'undefined', 'missing Wasm export: free_upscaler_ctx');
  assert(typeof wasmExports['sd_commit'] != 'undefined', 'missing Wasm export: sd_commit');
  assert(typeof wasmExports['sd_version'] != 'undefined', 'missing Wasm export: sd_version');
  assert(typeof wasmExports['ggml_backend_device_register'] != 'undefined', 'missing Wasm export: ggml_backend_device_register');
  assert(typeof wasmExports['ggml_backend_reg_count'] != 'undefined', 'missing Wasm export: ggml_backend_reg_count');
  assert(typeof wasmExports['ggml_backend_reg_get'] != 'undefined', 'missing Wasm export: ggml_backend_reg_get');
  assert(typeof wasmExports['ggml_backend_dev_by_name'] != 'undefined', 'missing Wasm export: ggml_backend_dev_by_name');
  assert(typeof wasmExports['ggml_backend_load'] != 'undefined', 'missing Wasm export: ggml_backend_load');
  assert(typeof wasmExports['ggml_backend_unload'] != 'undefined', 'missing Wasm export: ggml_backend_unload');
  assert(typeof wasmExports['ggml_backend_load_all_from_path'] != 'undefined', 'missing Wasm export: ggml_backend_load_all_from_path');
  assert(typeof wasmExports['ggml_backend_cpu_reg'] != 'undefined', 'missing Wasm export: ggml_backend_cpu_reg');
  assert(typeof wasmExports['ggml_get_type_traits_cpu'] != 'undefined', 'missing Wasm export: ggml_get_type_traits_cpu');
  assert(typeof wasmExports['ggml_numa_init'] != 'undefined', 'missing Wasm export: ggml_numa_init');
  assert(typeof wasmExports['ggml_is_numa'] != 'undefined', 'missing Wasm export: ggml_is_numa');
  assert(typeof wasmExports['ggml_new_i32'] != 'undefined', 'missing Wasm export: ggml_new_i32');
  assert(typeof wasmExports['ggml_set_i32'] != 'undefined', 'missing Wasm export: ggml_set_i32');
  assert(typeof wasmExports['ggml_new_f32'] != 'undefined', 'missing Wasm export: ggml_new_f32');
  assert(typeof wasmExports['ggml_get_no_alloc'] != 'undefined', 'missing Wasm export: ggml_get_no_alloc');
  assert(typeof wasmExports['ggml_nrows'] != 'undefined', 'missing Wasm export: ggml_nrows');
  assert(typeof wasmExports['ggml_get_i32_1d'] != 'undefined', 'missing Wasm export: ggml_get_i32_1d');
  assert(typeof wasmExports['ggml_get_i32_nd'] != 'undefined', 'missing Wasm export: ggml_get_i32_nd');
  assert(typeof wasmExports['ggml_set_i32_1d'] != 'undefined', 'missing Wasm export: ggml_set_i32_1d');
  assert(typeof wasmExports['ggml_set_i32_nd'] != 'undefined', 'missing Wasm export: ggml_set_i32_nd');
  assert(typeof wasmExports['ggml_get_f32_1d'] != 'undefined', 'missing Wasm export: ggml_get_f32_1d');
  assert(typeof wasmExports['ggml_get_f32_nd'] != 'undefined', 'missing Wasm export: ggml_get_f32_nd');
  assert(typeof wasmExports['ggml_set_f32_1d'] != 'undefined', 'missing Wasm export: ggml_set_f32_1d');
  assert(typeof wasmExports['ggml_set_f32_nd'] != 'undefined', 'missing Wasm export: ggml_set_f32_nd');
  assert(typeof wasmExports['ggml_threadpool_free'] != 'undefined', 'missing Wasm export: ggml_threadpool_free');
  assert(typeof wasmExports['ggml_threadpool_pause'] != 'undefined', 'missing Wasm export: ggml_threadpool_pause');
  assert(typeof wasmExports['ggml_threadpool_resume'] != 'undefined', 'missing Wasm export: ggml_threadpool_resume');
  assert(typeof wasmExports['ggml_is_empty'] != 'undefined', 'missing Wasm export: ggml_is_empty');
  assert(typeof wasmExports['ggml_threadpool_new'] != 'undefined', 'missing Wasm export: ggml_threadpool_new');
  assert(typeof wasmExports['ggml_graph_compute'] != 'undefined', 'missing Wasm export: ggml_graph_compute');
  assert(typeof wasmExports['ggml_cpu_init'] != 'undefined', 'missing Wasm export: ggml_cpu_init');
  assert(typeof wasmExports['ggml_new_buffer'] != 'undefined', 'missing Wasm export: ggml_new_buffer');
  assert(typeof wasmExports['ggml_cpu_fp32_to_fp32'] != 'undefined', 'missing Wasm export: ggml_cpu_fp32_to_fp32');
  assert(typeof wasmExports['ggml_cpu_fp32_to_fp16'] != 'undefined', 'missing Wasm export: ggml_cpu_fp32_to_fp16');
  assert(typeof wasmExports['ggml_cpu_fp16_to_fp32'] != 'undefined', 'missing Wasm export: ggml_cpu_fp16_to_fp32');
  assert(typeof wasmExports['ggml_cpu_fp32_to_bf16'] != 'undefined', 'missing Wasm export: ggml_cpu_fp32_to_bf16');
  assert(typeof wasmExports['ggml_cpu_fp32_to_i32'] != 'undefined', 'missing Wasm export: ggml_cpu_fp32_to_i32');
  assert(typeof wasmExports['ggml_cpu_bf16_to_fp32'] != 'undefined', 'missing Wasm export: ggml_cpu_bf16_to_fp32');
  assert(typeof wasmExports['ggml_cpu_has_avx'] != 'undefined', 'missing Wasm export: ggml_cpu_has_avx');
  assert(typeof wasmExports['ggml_cpu_has_avx_vnni'] != 'undefined', 'missing Wasm export: ggml_cpu_has_avx_vnni');
  assert(typeof wasmExports['ggml_cpu_has_avx2'] != 'undefined', 'missing Wasm export: ggml_cpu_has_avx2');
  assert(typeof wasmExports['ggml_cpu_has_avx512'] != 'undefined', 'missing Wasm export: ggml_cpu_has_avx512');
  assert(typeof wasmExports['ggml_cpu_has_avx512_vbmi'] != 'undefined', 'missing Wasm export: ggml_cpu_has_avx512_vbmi');
  assert(typeof wasmExports['ggml_cpu_has_avx512_vnni'] != 'undefined', 'missing Wasm export: ggml_cpu_has_avx512_vnni');
  assert(typeof wasmExports['ggml_cpu_has_avx512_bf16'] != 'undefined', 'missing Wasm export: ggml_cpu_has_avx512_bf16');
  assert(typeof wasmExports['ggml_cpu_has_amx_int8'] != 'undefined', 'missing Wasm export: ggml_cpu_has_amx_int8');
  assert(typeof wasmExports['ggml_cpu_has_bmi2'] != 'undefined', 'missing Wasm export: ggml_cpu_has_bmi2');
  assert(typeof wasmExports['ggml_cpu_has_fma'] != 'undefined', 'missing Wasm export: ggml_cpu_has_fma');
  assert(typeof wasmExports['ggml_cpu_has_arm_fma'] != 'undefined', 'missing Wasm export: ggml_cpu_has_arm_fma');
  assert(typeof wasmExports['ggml_cpu_has_riscv_v'] != 'undefined', 'missing Wasm export: ggml_cpu_has_riscv_v');
  assert(typeof wasmExports['ggml_cpu_get_rvv_vlen'] != 'undefined', 'missing Wasm export: ggml_cpu_get_rvv_vlen');
  assert(typeof wasmExports['ggml_cpu_has_f16c'] != 'undefined', 'missing Wasm export: ggml_cpu_has_f16c');
  assert(typeof wasmExports['ggml_cpu_has_fp16_va'] != 'undefined', 'missing Wasm export: ggml_cpu_has_fp16_va');
  assert(typeof wasmExports['ggml_cpu_has_wasm_simd'] != 'undefined', 'missing Wasm export: ggml_cpu_has_wasm_simd');
  assert(typeof wasmExports['ggml_cpu_has_llamafile'] != 'undefined', 'missing Wasm export: ggml_cpu_has_llamafile');
  assert(typeof wasmExports['ggml_cpu_has_sse3'] != 'undefined', 'missing Wasm export: ggml_cpu_has_sse3');
  assert(typeof wasmExports['ggml_cpu_has_ssse3'] != 'undefined', 'missing Wasm export: ggml_cpu_has_ssse3');
  assert(typeof wasmExports['ggml_cpu_has_vsx'] != 'undefined', 'missing Wasm export: ggml_cpu_has_vsx');
  assert(typeof wasmExports['ggml_cpu_has_vxe'] != 'undefined', 'missing Wasm export: ggml_cpu_has_vxe');
  assert(typeof wasmExports['ggml_cpu_has_neon'] != 'undefined', 'missing Wasm export: ggml_cpu_has_neon');
  assert(typeof wasmExports['ggml_cpu_has_dotprod'] != 'undefined', 'missing Wasm export: ggml_cpu_has_dotprod');
  assert(typeof wasmExports['ggml_cpu_has_sve'] != 'undefined', 'missing Wasm export: ggml_cpu_has_sve');
  assert(typeof wasmExports['ggml_cpu_has_matmul_int8'] != 'undefined', 'missing Wasm export: ggml_cpu_has_matmul_int8');
  assert(typeof wasmExports['ggml_cpu_get_sve_cnt'] != 'undefined', 'missing Wasm export: ggml_cpu_get_sve_cnt');
  assert(typeof wasmExports['ggml_cpu_has_sme'] != 'undefined', 'missing Wasm export: ggml_cpu_has_sme');
  assert(typeof wasmExports['ggml_cpu_has_sme2'] != 'undefined', 'missing Wasm export: ggml_cpu_has_sme2');
  assert(typeof wasmExports['ggml_guid_matches'] != 'undefined', 'missing Wasm export: ggml_guid_matches');
  assert(typeof wasmExports['ggml_backend_cpu_set_threadpool'] != 'undefined', 'missing Wasm export: ggml_backend_cpu_set_threadpool');
  assert(typeof wasmExports['ggml_backend_cpu_set_abort_callback'] != 'undefined', 'missing Wasm export: ggml_backend_cpu_set_abort_callback');
  assert(typeof wasmExports['ggml_backend_cpu_set_use_ref'] != 'undefined', 'missing Wasm export: ggml_backend_cpu_set_use_ref');
  assert(typeof wasmExports['ggml_backend_cpu_buffer_type'] != 'undefined', 'missing Wasm export: ggml_backend_cpu_buffer_type');
  assert(typeof wasmExports['ggml_can_repeat'] != 'undefined', 'missing Wasm export: ggml_can_repeat');
  assert(typeof wasmExports['ggml_is_contiguous_rows'] != 'undefined', 'missing Wasm export: ggml_is_contiguous_rows');
  assert(typeof wasmExports['ggml_is_scalar'] != 'undefined', 'missing Wasm export: ggml_is_scalar');
  assert(typeof wasmExports['ggml_rope_yarn_corr_dims'] != 'undefined', 'missing Wasm export: ggml_rope_yarn_corr_dims');
  assert(typeof wasmExports['ggml_is_contiguous_channels'] != 'undefined', 'missing Wasm export: ggml_is_contiguous_channels');
  assert(typeof wasmExports['ggml_get_data_f32'] != 'undefined', 'missing Wasm export: ggml_get_data_f32');
  assert(typeof wasmExports['ggml_are_same_stride'] != 'undefined', 'missing Wasm export: ggml_are_same_stride');
  assert(typeof wasmExports['ggml_unary_op_name'] != 'undefined', 'missing Wasm export: ggml_unary_op_name');
  assert(typeof wasmExports['ggml_set_abort_callback'] != 'undefined', 'missing Wasm export: ggml_set_abort_callback');
  assert(typeof wasmExports['ggml_fp32_to_bf16_row_ref'] != 'undefined', 'missing Wasm export: ggml_fp32_to_bf16_row_ref');
  assert(typeof wasmExports['ggml_version'] != 'undefined', 'missing Wasm export: ggml_version');
  assert(typeof wasmExports['ggml_commit'] != 'undefined', 'missing Wasm export: ggml_commit');
  assert(typeof wasmExports['ggml_time_init'] != 'undefined', 'missing Wasm export: ggml_time_init');
  assert(typeof wasmExports['ggml_cycles'] != 'undefined', 'missing Wasm export: ggml_cycles');
  assert(typeof wasmExports['ggml_cycles_per_ms'] != 'undefined', 'missing Wasm export: ggml_cycles_per_ms');
  assert(typeof wasmExports['ggml_print_object'] != 'undefined', 'missing Wasm export: ggml_print_object');
  assert(typeof wasmExports['ggml_print_objects'] != 'undefined', 'missing Wasm export: ggml_print_objects');
  assert(typeof wasmExports['ggml_nbytes_pad'] != 'undefined', 'missing Wasm export: ggml_nbytes_pad');
  assert(typeof wasmExports['ggml_op_symbol'] != 'undefined', 'missing Wasm export: ggml_op_symbol');
  assert(typeof wasmExports['ggml_glu_op_name'] != 'undefined', 'missing Wasm export: ggml_glu_op_name');
  assert(typeof wasmExports['ggml_op_desc'] != 'undefined', 'missing Wasm export: ggml_op_desc');
  assert(typeof wasmExports['ggml_is_matrix'] != 'undefined', 'missing Wasm export: ggml_is_matrix');
  assert(typeof wasmExports['ggml_is_3d'] != 'undefined', 'missing Wasm export: ggml_is_3d');
  assert(typeof wasmExports['ggml_ftype_to_ggml_type'] != 'undefined', 'missing Wasm export: ggml_ftype_to_ggml_type');
  assert(typeof wasmExports['ggml_is_contiguous_0'] != 'undefined', 'missing Wasm export: ggml_is_contiguous_0');
  assert(typeof wasmExports['ggml_is_contiguous_2'] != 'undefined', 'missing Wasm export: ggml_is_contiguous_2');
  assert(typeof wasmExports['ggml_is_contiguous_to_1'] != 'undefined', 'missing Wasm export: ggml_is_contiguous_to_1');
  assert(typeof wasmExports['ggml_is_contiguous_to_2'] != 'undefined', 'missing Wasm export: ggml_is_contiguous_to_2');
  assert(typeof wasmExports['ggml_is_contiguous_to_3'] != 'undefined', 'missing Wasm export: ggml_is_contiguous_to_3');
  assert(typeof wasmExports['ggml_is_contiguously_allocated'] != 'undefined', 'missing Wasm export: ggml_is_contiguously_allocated');
  assert(typeof wasmExports['ggml_is_permuted'] != 'undefined', 'missing Wasm export: ggml_is_permuted');
  assert(typeof wasmExports['ggml_is_view'] != 'undefined', 'missing Wasm export: ggml_is_view');
  assert(typeof wasmExports['ggml_reset'] != 'undefined', 'missing Wasm export: ggml_reset');
  assert(typeof wasmExports['ggml_used_mem'] != 'undefined', 'missing Wasm export: ggml_used_mem');
  assert(typeof wasmExports['ggml_set_no_alloc'] != 'undefined', 'missing Wasm export: ggml_set_no_alloc');
  assert(typeof wasmExports['ggml_get_mem_buffer'] != 'undefined', 'missing Wasm export: ggml_get_mem_buffer');
  assert(typeof wasmExports['ggml_get_mem_size'] != 'undefined', 'missing Wasm export: ggml_get_mem_size');
  assert(typeof wasmExports['ggml_get_max_tensor_size'] != 'undefined', 'missing Wasm export: ggml_get_max_tensor_size');
  assert(typeof wasmExports['ggml_get_data'] != 'undefined', 'missing Wasm export: ggml_get_data');
  assert(typeof wasmExports['ggml_view_tensor'] != 'undefined', 'missing Wasm export: ggml_view_tensor');
  assert(typeof wasmExports['ggml_dup'] != 'undefined', 'missing Wasm export: ggml_dup');
  assert(typeof wasmExports['ggml_dup_inplace'] != 'undefined', 'missing Wasm export: ggml_dup_inplace');
  assert(typeof wasmExports['ggml_add_cast'] != 'undefined', 'missing Wasm export: ggml_add_cast');
  assert(typeof wasmExports['ggml_acc'] != 'undefined', 'missing Wasm export: ggml_acc');
  assert(typeof wasmExports['ggml_acc_inplace'] != 'undefined', 'missing Wasm export: ggml_acc_inplace');
  assert(typeof wasmExports['ggml_sub_inplace'] != 'undefined', 'missing Wasm export: ggml_sub_inplace');
  assert(typeof wasmExports['ggml_div_inplace'] != 'undefined', 'missing Wasm export: ggml_div_inplace');
  assert(typeof wasmExports['ggml_sqr_inplace'] != 'undefined', 'missing Wasm export: ggml_sqr_inplace');
  assert(typeof wasmExports['ggml_sqrt_inplace'] != 'undefined', 'missing Wasm export: ggml_sqrt_inplace');
  assert(typeof wasmExports['ggml_log_inplace'] != 'undefined', 'missing Wasm export: ggml_log_inplace');
  assert(typeof wasmExports['ggml_expm1'] != 'undefined', 'missing Wasm export: ggml_expm1');
  assert(typeof wasmExports['ggml_unary'] != 'undefined', 'missing Wasm export: ggml_unary');
  assert(typeof wasmExports['ggml_expm1_inplace'] != 'undefined', 'missing Wasm export: ggml_expm1_inplace');
  assert(typeof wasmExports['ggml_unary_inplace'] != 'undefined', 'missing Wasm export: ggml_unary_inplace');
  assert(typeof wasmExports['ggml_softplus_inplace'] != 'undefined', 'missing Wasm export: ggml_softplus_inplace');
  assert(typeof wasmExports['ggml_sin_inplace'] != 'undefined', 'missing Wasm export: ggml_sin_inplace');
  assert(typeof wasmExports['ggml_cos_inplace'] != 'undefined', 'missing Wasm export: ggml_cos_inplace');
  assert(typeof wasmExports['ggml_cumsum'] != 'undefined', 'missing Wasm export: ggml_cumsum');
  assert(typeof wasmExports['ggml_count_equal'] != 'undefined', 'missing Wasm export: ggml_count_equal');
  assert(typeof wasmExports['ggml_repeat_back'] != 'undefined', 'missing Wasm export: ggml_repeat_back');
  assert(typeof wasmExports['ggml_abs'] != 'undefined', 'missing Wasm export: ggml_abs');
  assert(typeof wasmExports['ggml_abs_inplace'] != 'undefined', 'missing Wasm export: ggml_abs_inplace');
  assert(typeof wasmExports['ggml_sgn'] != 'undefined', 'missing Wasm export: ggml_sgn');
  assert(typeof wasmExports['ggml_sgn_inplace'] != 'undefined', 'missing Wasm export: ggml_sgn_inplace');
  assert(typeof wasmExports['ggml_neg_inplace'] != 'undefined', 'missing Wasm export: ggml_neg_inplace');
  assert(typeof wasmExports['ggml_step_inplace'] != 'undefined', 'missing Wasm export: ggml_step_inplace');
  assert(typeof wasmExports['ggml_elu'] != 'undefined', 'missing Wasm export: ggml_elu');
  assert(typeof wasmExports['ggml_elu_inplace'] != 'undefined', 'missing Wasm export: ggml_elu_inplace');
  assert(typeof wasmExports['ggml_relu'] != 'undefined', 'missing Wasm export: ggml_relu');
  assert(typeof wasmExports['ggml_sigmoid_inplace'] != 'undefined', 'missing Wasm export: ggml_sigmoid_inplace');
  assert(typeof wasmExports['ggml_xielu'] != 'undefined', 'missing Wasm export: ggml_xielu');
  assert(typeof wasmExports['ggml_silu_back'] != 'undefined', 'missing Wasm export: ggml_silu_back');
  assert(typeof wasmExports['ggml_hardswish'] != 'undefined', 'missing Wasm export: ggml_hardswish');
  assert(typeof wasmExports['ggml_hardsigmoid'] != 'undefined', 'missing Wasm export: ggml_hardsigmoid');
  assert(typeof wasmExports['ggml_exp_inplace'] != 'undefined', 'missing Wasm export: ggml_exp_inplace');
  assert(typeof wasmExports['ggml_floor'] != 'undefined', 'missing Wasm export: ggml_floor');
  assert(typeof wasmExports['ggml_floor_inplace'] != 'undefined', 'missing Wasm export: ggml_floor_inplace');
  assert(typeof wasmExports['ggml_ceil'] != 'undefined', 'missing Wasm export: ggml_ceil');
  assert(typeof wasmExports['ggml_ceil_inplace'] != 'undefined', 'missing Wasm export: ggml_ceil_inplace');
  assert(typeof wasmExports['ggml_round'] != 'undefined', 'missing Wasm export: ggml_round');
  assert(typeof wasmExports['ggml_round_inplace'] != 'undefined', 'missing Wasm export: ggml_round_inplace');
  assert(typeof wasmExports['ggml_trunc'] != 'undefined', 'missing Wasm export: ggml_trunc');
  assert(typeof wasmExports['ggml_trunc_inplace'] != 'undefined', 'missing Wasm export: ggml_trunc_inplace');
  assert(typeof wasmExports['ggml_glu'] != 'undefined', 'missing Wasm export: ggml_glu');
  assert(typeof wasmExports['ggml_glu_split'] != 'undefined', 'missing Wasm export: ggml_glu_split');
  assert(typeof wasmExports['ggml_reglu'] != 'undefined', 'missing Wasm export: ggml_reglu');
  assert(typeof wasmExports['ggml_reglu_swapped'] != 'undefined', 'missing Wasm export: ggml_reglu_swapped');
  assert(typeof wasmExports['ggml_reglu_split'] != 'undefined', 'missing Wasm export: ggml_reglu_split');
  assert(typeof wasmExports['ggml_geglu'] != 'undefined', 'missing Wasm export: ggml_geglu');
  assert(typeof wasmExports['ggml_geglu_erf'] != 'undefined', 'missing Wasm export: ggml_geglu_erf');
  assert(typeof wasmExports['ggml_geglu_erf_swapped'] != 'undefined', 'missing Wasm export: ggml_geglu_erf_swapped');
  assert(typeof wasmExports['ggml_geglu_erf_split'] != 'undefined', 'missing Wasm export: ggml_geglu_erf_split');
  assert(typeof wasmExports['ggml_geglu_quick'] != 'undefined', 'missing Wasm export: ggml_geglu_quick');
  assert(typeof wasmExports['ggml_geglu_quick_swapped'] != 'undefined', 'missing Wasm export: ggml_geglu_quick_swapped');
  assert(typeof wasmExports['ggml_geglu_quick_split'] != 'undefined', 'missing Wasm export: ggml_geglu_quick_split');
  assert(typeof wasmExports['ggml_swiglu_clamp'] != 'undefined', 'missing Wasm export: ggml_swiglu_clamp');
  assert(typeof wasmExports['ggml_rms_norm_back'] != 'undefined', 'missing Wasm export: ggml_rms_norm_back');
  assert(typeof wasmExports['ggml_group_norm_inplace'] != 'undefined', 'missing Wasm export: ggml_group_norm_inplace');
  assert(typeof wasmExports['ggml_l2_norm_inplace'] != 'undefined', 'missing Wasm export: ggml_l2_norm_inplace');
  assert(typeof wasmExports['ggml_prec_set_src'] != 'undefined', 'missing Wasm export: ggml_prec_set_src');
  assert(typeof wasmExports['ggml_mul_mat_set_hint'] != 'undefined', 'missing Wasm export: ggml_mul_mat_set_hint');
  assert(typeof wasmExports['ggml_out_prod'] != 'undefined', 'missing Wasm export: ggml_out_prod');
  assert(typeof wasmExports['ggml_scale_bias_inplace'] != 'undefined', 'missing Wasm export: ggml_scale_bias_inplace');
  assert(typeof wasmExports['ggml_set'] != 'undefined', 'missing Wasm export: ggml_set');
  assert(typeof wasmExports['ggml_set_1d'] != 'undefined', 'missing Wasm export: ggml_set_1d');
  assert(typeof wasmExports['ggml_set_1d_inplace'] != 'undefined', 'missing Wasm export: ggml_set_1d_inplace');
  assert(typeof wasmExports['ggml_set_2d'] != 'undefined', 'missing Wasm export: ggml_set_2d');
  assert(typeof wasmExports['ggml_set_2d_inplace'] != 'undefined', 'missing Wasm export: ggml_set_2d_inplace');
  assert(typeof wasmExports['ggml_cont_1d'] != 'undefined', 'missing Wasm export: ggml_cont_1d');
  assert(typeof wasmExports['ggml_cont_4d'] != 'undefined', 'missing Wasm export: ggml_cont_4d');
  assert(typeof wasmExports['ggml_cont_2d'] != 'undefined', 'missing Wasm export: ggml_cont_2d');
  assert(typeof wasmExports['ggml_cont_3d'] != 'undefined', 'missing Wasm export: ggml_cont_3d');
  assert(typeof wasmExports['ggml_get_rows_back'] != 'undefined', 'missing Wasm export: ggml_get_rows_back');
  assert(typeof wasmExports['ggml_diag'] != 'undefined', 'missing Wasm export: ggml_diag');
  assert(typeof wasmExports['ggml_diag_mask_inf_inplace'] != 'undefined', 'missing Wasm export: ggml_diag_mask_inf_inplace');
  assert(typeof wasmExports['ggml_diag_mask_zero'] != 'undefined', 'missing Wasm export: ggml_diag_mask_zero');
  assert(typeof wasmExports['ggml_diag_mask_zero_inplace'] != 'undefined', 'missing Wasm export: ggml_diag_mask_zero_inplace');
  assert(typeof wasmExports['ggml_clamp_inplace'] != 'undefined', 'missing Wasm export: ggml_clamp_inplace');
  assert(typeof wasmExports['ggml_soft_max_ext_back'] != 'undefined', 'missing Wasm export: ggml_soft_max_ext_back');
  assert(typeof wasmExports['ggml_soft_max_ext_back_inplace'] != 'undefined', 'missing Wasm export: ggml_soft_max_ext_back_inplace');
  assert(typeof wasmExports['ggml_rope'] != 'undefined', 'missing Wasm export: ggml_rope');
  assert(typeof wasmExports['ggml_rope_multi_inplace'] != 'undefined', 'missing Wasm export: ggml_rope_multi_inplace');
  assert(typeof wasmExports['ggml_rope_inplace'] != 'undefined', 'missing Wasm export: ggml_rope_inplace');
  assert(typeof wasmExports['ggml_rope_ext_inplace'] != 'undefined', 'missing Wasm export: ggml_rope_ext_inplace');
  assert(typeof wasmExports['ggml_rope_ext_back'] != 'undefined', 'missing Wasm export: ggml_rope_ext_back');
  assert(typeof wasmExports['ggml_rope_multi_back'] != 'undefined', 'missing Wasm export: ggml_rope_multi_back');
  assert(typeof wasmExports['ggml_rope_set_offset'] != 'undefined', 'missing Wasm export: ggml_rope_set_offset');
  assert(typeof wasmExports['ggml_im2col_back'] != 'undefined', 'missing Wasm export: ggml_im2col_back');
  assert(typeof wasmExports['ggml_conv_1d_ph'] != 'undefined', 'missing Wasm export: ggml_conv_1d_ph');
  assert(typeof wasmExports['ggml_conv_1d_dw_ph'] != 'undefined', 'missing Wasm export: ggml_conv_1d_dw_ph');
  assert(typeof wasmExports['ggml_col2im_1d'] != 'undefined', 'missing Wasm export: ggml_col2im_1d');
  assert(typeof wasmExports['ggml_conv_2d_sk_p0'] != 'undefined', 'missing Wasm export: ggml_conv_2d_sk_p0');
  assert(typeof wasmExports['ggml_conv_2d_s1_ph'] != 'undefined', 'missing Wasm export: ggml_conv_2d_s1_ph');
  assert(typeof wasmExports['ggml_conv_transpose_2d_p0'] != 'undefined', 'missing Wasm export: ggml_conv_transpose_2d_p0');
  assert(typeof wasmExports['ggml_pool_1d'] != 'undefined', 'missing Wasm export: ggml_pool_1d');
  assert(typeof wasmExports['ggml_pool_2d_back'] != 'undefined', 'missing Wasm export: ggml_pool_2d_back');
  assert(typeof wasmExports['ggml_pad_circular'] != 'undefined', 'missing Wasm export: ggml_pad_circular');
  assert(typeof wasmExports['ggml_pad_reflect_1d'] != 'undefined', 'missing Wasm export: ggml_pad_reflect_1d');
  assert(typeof wasmExports['ggml_tri'] != 'undefined', 'missing Wasm export: ggml_tri');
  assert(typeof wasmExports['ggml_fill'] != 'undefined', 'missing Wasm export: ggml_fill');
  assert(typeof wasmExports['ggml_fill_inplace'] != 'undefined', 'missing Wasm export: ggml_fill_inplace');
  assert(typeof wasmExports['ggml_argsort'] != 'undefined', 'missing Wasm export: ggml_argsort');
  assert(typeof wasmExports['ggml_top_k'] != 'undefined', 'missing Wasm export: ggml_top_k');
  assert(typeof wasmExports['ggml_flash_attn_ext_get_prec'] != 'undefined', 'missing Wasm export: ggml_flash_attn_ext_get_prec');
  assert(typeof wasmExports['ggml_flash_attn_ext_set_n_kv_max'] != 'undefined', 'missing Wasm export: ggml_flash_attn_ext_set_n_kv_max');
  assert(typeof wasmExports['ggml_flash_attn_back'] != 'undefined', 'missing Wasm export: ggml_flash_attn_back');
  assert(typeof wasmExports['ggml_ssm_conv'] != 'undefined', 'missing Wasm export: ggml_ssm_conv');
  assert(typeof wasmExports['ggml_ssm_scan'] != 'undefined', 'missing Wasm export: ggml_ssm_scan');
  assert(typeof wasmExports['ggml_win_part'] != 'undefined', 'missing Wasm export: ggml_win_part');
  assert(typeof wasmExports['ggml_win_unpart'] != 'undefined', 'missing Wasm export: ggml_win_unpart');
  assert(typeof wasmExports['ggml_get_rel_pos'] != 'undefined', 'missing Wasm export: ggml_get_rel_pos');
  assert(typeof wasmExports['ggml_add_rel_pos'] != 'undefined', 'missing Wasm export: ggml_add_rel_pos');
  assert(typeof wasmExports['ggml_add_rel_pos_inplace'] != 'undefined', 'missing Wasm export: ggml_add_rel_pos_inplace');
  assert(typeof wasmExports['ggml_rwkv_wkv6'] != 'undefined', 'missing Wasm export: ggml_rwkv_wkv6');
  assert(typeof wasmExports['ggml_gated_linear_attn'] != 'undefined', 'missing Wasm export: ggml_gated_linear_attn');
  assert(typeof wasmExports['ggml_rwkv_wkv7'] != 'undefined', 'missing Wasm export: ggml_rwkv_wkv7');
  assert(typeof wasmExports['ggml_map_custom1'] != 'undefined', 'missing Wasm export: ggml_map_custom1');
  assert(typeof wasmExports['ggml_map_custom1_inplace'] != 'undefined', 'missing Wasm export: ggml_map_custom1_inplace');
  assert(typeof wasmExports['ggml_map_custom2'] != 'undefined', 'missing Wasm export: ggml_map_custom2');
  assert(typeof wasmExports['ggml_map_custom2_inplace'] != 'undefined', 'missing Wasm export: ggml_map_custom2_inplace');
  assert(typeof wasmExports['ggml_map_custom3'] != 'undefined', 'missing Wasm export: ggml_map_custom3');
  assert(typeof wasmExports['ggml_map_custom3_inplace'] != 'undefined', 'missing Wasm export: ggml_map_custom3_inplace');
  assert(typeof wasmExports['ggml_custom_inplace'] != 'undefined', 'missing Wasm export: ggml_custom_inplace');
  assert(typeof wasmExports['ggml_cross_entropy_loss'] != 'undefined', 'missing Wasm export: ggml_cross_entropy_loss');
  assert(typeof wasmExports['ggml_cross_entropy_loss_back'] != 'undefined', 'missing Wasm export: ggml_cross_entropy_loss_back');
  assert(typeof wasmExports['ggml_opt_step_adamw'] != 'undefined', 'missing Wasm export: ggml_opt_step_adamw');
  assert(typeof wasmExports['ggml_opt_step_sgd'] != 'undefined', 'missing Wasm export: ggml_opt_step_sgd');
  assert(typeof wasmExports['ggml_solve_tri'] != 'undefined', 'missing Wasm export: ggml_solve_tri');
  assert(typeof wasmExports['ggml_lightning_indexer'] != 'undefined', 'missing Wasm export: ggml_lightning_indexer');
  assert(typeof wasmExports['ggml_dsv4_hc_comb'] != 'undefined', 'missing Wasm export: ggml_dsv4_hc_comb');
  assert(typeof wasmExports['ggml_dsv4_hc_pre'] != 'undefined', 'missing Wasm export: ggml_dsv4_hc_pre');
  assert(typeof wasmExports['ggml_dsv4_hc_post'] != 'undefined', 'missing Wasm export: ggml_dsv4_hc_post');
  assert(typeof wasmExports['ggml_build_forward_order'] != 'undefined', 'missing Wasm export: ggml_build_forward_order');
  assert(typeof wasmExports['ggml_build_backward_expand'] != 'undefined', 'missing Wasm export: ggml_build_backward_expand');
  assert(typeof wasmExports['ggml_graph_cpy'] != 'undefined', 'missing Wasm export: ggml_graph_cpy');
  assert(typeof wasmExports['ggml_graph_dup'] != 'undefined', 'missing Wasm export: ggml_graph_dup');
  assert(typeof wasmExports['ggml_set_zero'] != 'undefined', 'missing Wasm export: ggml_set_zero');
  assert(typeof wasmExports['ggml_backend_tensor_memset'] != 'undefined', 'missing Wasm export: ggml_backend_tensor_memset');
  assert(typeof wasmExports['ggml_graph_reset'] != 'undefined', 'missing Wasm export: ggml_graph_reset');
  assert(typeof wasmExports['ggml_graph_get_grad_acc'] != 'undefined', 'missing Wasm export: ggml_graph_get_grad_acc');
  assert(typeof wasmExports['ggml_graph_size'] != 'undefined', 'missing Wasm export: ggml_graph_size');
  assert(typeof wasmExports['ggml_graph_nodes'] != 'undefined', 'missing Wasm export: ggml_graph_nodes');
  assert(typeof wasmExports['ggml_graph_get_tensor'] != 'undefined', 'missing Wasm export: ggml_graph_get_tensor');
  assert(typeof wasmExports['ggml_graph_get_grad'] != 'undefined', 'missing Wasm export: ggml_graph_get_grad');
  assert(typeof wasmExports['ggml_graph_print'] != 'undefined', 'missing Wasm export: ggml_graph_print');
  assert(typeof wasmExports['ggml_graph_dump_dot'] != 'undefined', 'missing Wasm export: ggml_graph_dump_dot');
  assert(typeof wasmExports['ggml_set_loss'] != 'undefined', 'missing Wasm export: ggml_set_loss');
  assert(typeof wasmExports['ggml_quantize_init'] != 'undefined', 'missing Wasm export: ggml_quantize_init');
  assert(typeof wasmExports['ggml_quantize_free'] != 'undefined', 'missing Wasm export: ggml_quantize_free');
  assert(typeof wasmExports['ggml_quantize_requires_imatrix'] != 'undefined', 'missing Wasm export: ggml_quantize_requires_imatrix');
  assert(typeof wasmExports['ggml_log_get'] != 'undefined', 'missing Wasm export: ggml_log_get');
  assert(typeof wasmExports['ggml_threadpool_params_init'] != 'undefined', 'missing Wasm export: ggml_threadpool_params_init');
  assert(typeof wasmExports['ggml_threadpool_params_match'] != 'undefined', 'missing Wasm export: ggml_threadpool_params_match');
  assert(typeof wasmExports['ggml_tallocr_alloc'] != 'undefined', 'missing Wasm export: ggml_tallocr_alloc');
  assert(typeof wasmExports['ggml_gallocr_new_n'] != 'undefined', 'missing Wasm export: ggml_gallocr_new_n');
  assert(typeof wasmExports['ggml_gallocr_reserve_n'] != 'undefined', 'missing Wasm export: ggml_gallocr_reserve_n');
  assert(typeof wasmExports['ggml_gallocr_reserve'] != 'undefined', 'missing Wasm export: ggml_gallocr_reserve');
  assert(typeof wasmExports['ggml_backend_buffer_reset'] != 'undefined', 'missing Wasm export: ggml_backend_buffer_reset');
  assert(typeof wasmExports['ggml_backend_view_init'] != 'undefined', 'missing Wasm export: ggml_backend_view_init');
  assert(typeof wasmExports['ggml_gallocr_get_buffer_size'] != 'undefined', 'missing Wasm export: ggml_gallocr_get_buffer_size');
  assert(typeof wasmExports['ggml_backend_alloc_ctx_tensors_from_buft_size'] != 'undefined', 'missing Wasm export: ggml_backend_alloc_ctx_tensors_from_buft_size');
  assert(typeof wasmExports['sd_bicore_set_buffer_callback_v1'] != 'undefined', 'missing Wasm export: sd_bicore_set_buffer_callback_v1');
  assert(typeof wasmExports['ggml_backend_buffer_name'] != 'undefined', 'missing Wasm export: ggml_backend_buffer_name');
  assert(typeof wasmExports['ggml_backend_buffer_init_tensor'] != 'undefined', 'missing Wasm export: ggml_backend_buffer_init_tensor');
  assert(typeof wasmExports['ggml_backend_buffer_clear'] != 'undefined', 'missing Wasm export: ggml_backend_buffer_clear');
  assert(typeof wasmExports['ggml_backend_buffer_get_max_size'] != 'undefined', 'missing Wasm export: ggml_backend_buffer_get_max_size');
  assert(typeof wasmExports['ggml_backend_guid'] != 'undefined', 'missing Wasm export: ggml_backend_guid');
  assert(typeof wasmExports['ggml_backend_get_max_size'] != 'undefined', 'missing Wasm export: ggml_backend_get_max_size');
  assert(typeof wasmExports['ggml_backend_tensor_set_2d_async'] != 'undefined', 'missing Wasm export: ggml_backend_tensor_set_2d_async');
  assert(typeof wasmExports['ggml_backend_tensor_get_2d_async'] != 'undefined', 'missing Wasm export: ggml_backend_tensor_get_2d_async');
  assert(typeof wasmExports['ggml_backend_tensor_set_2d'] != 'undefined', 'missing Wasm export: ggml_backend_tensor_set_2d');
  assert(typeof wasmExports['ggml_backend_tensor_get_2d'] != 'undefined', 'missing Wasm export: ggml_backend_tensor_get_2d');
  assert(typeof wasmExports['ggml_backend_graph_plan_create'] != 'undefined', 'missing Wasm export: ggml_backend_graph_plan_create');
  assert(typeof wasmExports['ggml_backend_graph_plan_free'] != 'undefined', 'missing Wasm export: ggml_backend_graph_plan_free');
  assert(typeof wasmExports['ggml_backend_graph_plan_compute'] != 'undefined', 'missing Wasm export: ggml_backend_graph_plan_compute');
  assert(typeof wasmExports['ggml_backend_dev_supports_buft'] != 'undefined', 'missing Wasm export: ggml_backend_dev_supports_buft');
  assert(typeof wasmExports['ggml_backend_offload_op'] != 'undefined', 'missing Wasm export: ggml_backend_offload_op');
  assert(typeof wasmExports['ggml_backend_dev_offload_op'] != 'undefined', 'missing Wasm export: ggml_backend_dev_offload_op');
  assert(typeof wasmExports['ggml_backend_event_wait'] != 'undefined', 'missing Wasm export: ggml_backend_event_wait');
  assert(typeof wasmExports['ggml_backend_sched_split_graph'] != 'undefined', 'missing Wasm export: ggml_backend_sched_split_graph');
  assert(typeof wasmExports['ggml_backend_sched_reserve'] != 'undefined', 'missing Wasm export: ggml_backend_sched_reserve');
  assert(typeof wasmExports['ggml_backend_sched_get_n_splits'] != 'undefined', 'missing Wasm export: ggml_backend_sched_get_n_splits');
  assert(typeof wasmExports['ggml_backend_sched_get_n_copies'] != 'undefined', 'missing Wasm export: ggml_backend_sched_get_n_copies');
  assert(typeof wasmExports['ggml_backend_sched_get_n_backends'] != 'undefined', 'missing Wasm export: ggml_backend_sched_get_n_backends');
  assert(typeof wasmExports['ggml_backend_sched_get_backend'] != 'undefined', 'missing Wasm export: ggml_backend_sched_get_backend');
  assert(typeof wasmExports['ggml_backend_sched_get_buffer_type'] != 'undefined', 'missing Wasm export: ggml_backend_sched_get_buffer_type');
  assert(typeof wasmExports['ggml_backend_compare_graph_backend'] != 'undefined', 'missing Wasm export: ggml_backend_compare_graph_backend');
  assert(typeof wasmExports['ggml_backend_meta_split_axis_name'] != 'undefined', 'missing Wasm export: ggml_backend_meta_split_axis_name');
  assert(typeof wasmExports['ggml_backend_meta_device'] != 'undefined', 'missing Wasm export: ggml_backend_meta_device');
  assert(typeof wasmExports['ggml_validate_row_data'] != 'undefined', 'missing Wasm export: ggml_validate_row_data');
  assert(typeof wasmExports['gguf_find_key'] != 'undefined', 'missing Wasm export: gguf_find_key');
  assert(typeof wasmExports['gguf_get_kv_type'] != 'undefined', 'missing Wasm export: gguf_get_kv_type');
  assert(typeof wasmExports['gguf_type_name'] != 'undefined', 'missing Wasm export: gguf_type_name');
  assert(typeof wasmExports['gguf_get_val_u32'] != 'undefined', 'missing Wasm export: gguf_get_val_u32');
  assert(typeof wasmExports['strerror'] != 'undefined', 'missing Wasm export: strerror');
  assert(typeof wasmExports['gguf_get_version'] != 'undefined', 'missing Wasm export: gguf_get_version');
  assert(typeof wasmExports['gguf_get_alignment'] != 'undefined', 'missing Wasm export: gguf_get_alignment');
  assert(typeof wasmExports['gguf_get_data_offset'] != 'undefined', 'missing Wasm export: gguf_get_data_offset');
  assert(typeof wasmExports['gguf_get_n_kv'] != 'undefined', 'missing Wasm export: gguf_get_n_kv');
  assert(typeof wasmExports['gguf_get_key'] != 'undefined', 'missing Wasm export: gguf_get_key');
  assert(typeof wasmExports['gguf_get_arr_type'] != 'undefined', 'missing Wasm export: gguf_get_arr_type');
  assert(typeof wasmExports['gguf_get_arr_data'] != 'undefined', 'missing Wasm export: gguf_get_arr_data');
  assert(typeof wasmExports['gguf_get_arr_str'] != 'undefined', 'missing Wasm export: gguf_get_arr_str');
  assert(typeof wasmExports['gguf_get_arr_n'] != 'undefined', 'missing Wasm export: gguf_get_arr_n');
  assert(typeof wasmExports['gguf_get_val_u8'] != 'undefined', 'missing Wasm export: gguf_get_val_u8');
  assert(typeof wasmExports['gguf_get_val_i8'] != 'undefined', 'missing Wasm export: gguf_get_val_i8');
  assert(typeof wasmExports['gguf_get_val_u16'] != 'undefined', 'missing Wasm export: gguf_get_val_u16');
  assert(typeof wasmExports['gguf_get_val_i16'] != 'undefined', 'missing Wasm export: gguf_get_val_i16');
  assert(typeof wasmExports['gguf_get_val_i32'] != 'undefined', 'missing Wasm export: gguf_get_val_i32');
  assert(typeof wasmExports['gguf_get_val_f32'] != 'undefined', 'missing Wasm export: gguf_get_val_f32');
  assert(typeof wasmExports['gguf_get_val_u64'] != 'undefined', 'missing Wasm export: gguf_get_val_u64');
  assert(typeof wasmExports['gguf_get_val_i64'] != 'undefined', 'missing Wasm export: gguf_get_val_i64');
  assert(typeof wasmExports['gguf_get_val_f64'] != 'undefined', 'missing Wasm export: gguf_get_val_f64');
  assert(typeof wasmExports['gguf_get_val_bool'] != 'undefined', 'missing Wasm export: gguf_get_val_bool');
  assert(typeof wasmExports['gguf_get_val_str'] != 'undefined', 'missing Wasm export: gguf_get_val_str');
  assert(typeof wasmExports['gguf_get_val_data'] != 'undefined', 'missing Wasm export: gguf_get_val_data');
  assert(typeof wasmExports['gguf_get_n_tensors'] != 'undefined', 'missing Wasm export: gguf_get_n_tensors');
  assert(typeof wasmExports['gguf_find_tensor'] != 'undefined', 'missing Wasm export: gguf_find_tensor');
  assert(typeof wasmExports['gguf_get_tensor_name'] != 'undefined', 'missing Wasm export: gguf_get_tensor_name');
  assert(typeof wasmExports['gguf_get_tensor_ne'] != 'undefined', 'missing Wasm export: gguf_get_tensor_ne');
  assert(typeof wasmExports['gguf_get_tensor_type'] != 'undefined', 'missing Wasm export: gguf_get_tensor_type');
  assert(typeof wasmExports['gguf_get_tensor_size'] != 'undefined', 'missing Wasm export: gguf_get_tensor_size');
  assert(typeof wasmExports['gguf_remove_key'] != 'undefined', 'missing Wasm export: gguf_remove_key');
  assert(typeof wasmExports['gguf_set_val_u8'] != 'undefined', 'missing Wasm export: gguf_set_val_u8');
  assert(typeof wasmExports['gguf_set_val_i8'] != 'undefined', 'missing Wasm export: gguf_set_val_i8');
  assert(typeof wasmExports['gguf_set_val_u16'] != 'undefined', 'missing Wasm export: gguf_set_val_u16');
  assert(typeof wasmExports['gguf_set_val_i16'] != 'undefined', 'missing Wasm export: gguf_set_val_i16');
  assert(typeof wasmExports['gguf_set_val_u32'] != 'undefined', 'missing Wasm export: gguf_set_val_u32');
  assert(typeof wasmExports['gguf_set_val_i32'] != 'undefined', 'missing Wasm export: gguf_set_val_i32');
  assert(typeof wasmExports['gguf_set_val_f32'] != 'undefined', 'missing Wasm export: gguf_set_val_f32');
  assert(typeof wasmExports['gguf_set_val_u64'] != 'undefined', 'missing Wasm export: gguf_set_val_u64');
  assert(typeof wasmExports['gguf_set_val_i64'] != 'undefined', 'missing Wasm export: gguf_set_val_i64');
  assert(typeof wasmExports['gguf_set_val_f64'] != 'undefined', 'missing Wasm export: gguf_set_val_f64');
  assert(typeof wasmExports['gguf_set_val_bool'] != 'undefined', 'missing Wasm export: gguf_set_val_bool');
  assert(typeof wasmExports['gguf_set_val_str'] != 'undefined', 'missing Wasm export: gguf_set_val_str');
  assert(typeof wasmExports['gguf_set_arr_data'] != 'undefined', 'missing Wasm export: gguf_set_arr_data');
  assert(typeof wasmExports['gguf_set_arr_str'] != 'undefined', 'missing Wasm export: gguf_set_arr_str');
  assert(typeof wasmExports['gguf_set_kv'] != 'undefined', 'missing Wasm export: gguf_set_kv');
  assert(typeof wasmExports['gguf_set_tensor_type'] != 'undefined', 'missing Wasm export: gguf_set_tensor_type');
  assert(typeof wasmExports['gguf_set_tensor_data'] != 'undefined', 'missing Wasm export: gguf_set_tensor_data');
  assert(typeof wasmExports['gguf_get_meta_data'] != 'undefined', 'missing Wasm export: gguf_get_meta_data');
  assert(typeof wasmExports['emwgpuCreateBindGroup'] != 'undefined', 'missing Wasm export: emwgpuCreateBindGroup');
  assert(typeof wasmExports['emwgpuCreateBindGroupLayout'] != 'undefined', 'missing Wasm export: emwgpuCreateBindGroupLayout');
  assert(typeof wasmExports['emwgpuCreateCommandBuffer'] != 'undefined', 'missing Wasm export: emwgpuCreateCommandBuffer');
  assert(typeof wasmExports['emwgpuCreateCommandEncoder'] != 'undefined', 'missing Wasm export: emwgpuCreateCommandEncoder');
  assert(typeof wasmExports['emwgpuCreateComputePassEncoder'] != 'undefined', 'missing Wasm export: emwgpuCreateComputePassEncoder');
  assert(typeof wasmExports['emwgpuCreateComputePipeline'] != 'undefined', 'missing Wasm export: emwgpuCreateComputePipeline');
  assert(typeof wasmExports['emwgpuCreateExternalTexture'] != 'undefined', 'missing Wasm export: emwgpuCreateExternalTexture');
  assert(typeof wasmExports['emwgpuCreatePipelineLayout'] != 'undefined', 'missing Wasm export: emwgpuCreatePipelineLayout');
  assert(typeof wasmExports['emwgpuCreateQuerySet'] != 'undefined', 'missing Wasm export: emwgpuCreateQuerySet');
  assert(typeof wasmExports['emwgpuCreateRenderBundle'] != 'undefined', 'missing Wasm export: emwgpuCreateRenderBundle');
  assert(typeof wasmExports['emwgpuCreateRenderBundleEncoder'] != 'undefined', 'missing Wasm export: emwgpuCreateRenderBundleEncoder');
  assert(typeof wasmExports['emwgpuCreateRenderPassEncoder'] != 'undefined', 'missing Wasm export: emwgpuCreateRenderPassEncoder');
  assert(typeof wasmExports['emwgpuCreateRenderPipeline'] != 'undefined', 'missing Wasm export: emwgpuCreateRenderPipeline');
  assert(typeof wasmExports['emwgpuCreateSampler'] != 'undefined', 'missing Wasm export: emwgpuCreateSampler');
  assert(typeof wasmExports['emwgpuCreateSurface'] != 'undefined', 'missing Wasm export: emwgpuCreateSurface');
  assert(typeof wasmExports['emwgpuCreateTexture'] != 'undefined', 'missing Wasm export: emwgpuCreateTexture');
  assert(typeof wasmExports['emwgpuCreateTextureView'] != 'undefined', 'missing Wasm export: emwgpuCreateTextureView');
  assert(typeof wasmExports['emwgpuCreateAdapter'] != 'undefined', 'missing Wasm export: emwgpuCreateAdapter');
  assert(typeof wasmExports['emwgpuImportBuffer'] != 'undefined', 'missing Wasm export: emwgpuImportBuffer');
  assert(typeof wasmExports['emwgpuCreateDevice'] != 'undefined', 'missing Wasm export: emwgpuCreateDevice');
  assert(typeof wasmExports['emwgpuCreateQueue'] != 'undefined', 'missing Wasm export: emwgpuCreateQueue');
  assert(typeof wasmExports['emwgpuCreateShaderModule'] != 'undefined', 'missing Wasm export: emwgpuCreateShaderModule');
  assert(typeof wasmExports['emwgpuOnCompilationInfoCompleted'] != 'undefined', 'missing Wasm export: emwgpuOnCompilationInfoCompleted');
  assert(typeof wasmExports['emwgpuOnCreateComputePipelineCompleted'] != 'undefined', 'missing Wasm export: emwgpuOnCreateComputePipelineCompleted');
  assert(typeof wasmExports['emwgpuOnCreateRenderPipelineCompleted'] != 'undefined', 'missing Wasm export: emwgpuOnCreateRenderPipelineCompleted');
  assert(typeof wasmExports['emwgpuOnDeviceLostCompleted'] != 'undefined', 'missing Wasm export: emwgpuOnDeviceLostCompleted');
  assert(typeof wasmExports['emwgpuOnMapAsyncCompleted'] != 'undefined', 'missing Wasm export: emwgpuOnMapAsyncCompleted');
  assert(typeof wasmExports['emwgpuOnPopErrorScopeCompleted'] != 'undefined', 'missing Wasm export: emwgpuOnPopErrorScopeCompleted');
  assert(typeof wasmExports['emwgpuOnRequestAdapterCompleted'] != 'undefined', 'missing Wasm export: emwgpuOnRequestAdapterCompleted');
  assert(typeof wasmExports['emwgpuOnRequestDeviceCompleted'] != 'undefined', 'missing Wasm export: emwgpuOnRequestDeviceCompleted');
  assert(typeof wasmExports['emwgpuOnWorkDoneCompleted'] != 'undefined', 'missing Wasm export: emwgpuOnWorkDoneCompleted');
  assert(typeof wasmExports['emwgpuOnUncapturedError'] != 'undefined', 'missing Wasm export: emwgpuOnUncapturedError');
  assert(typeof wasmExports['emscripten_stack_get_end'] != 'undefined', 'missing Wasm export: emscripten_stack_get_end');
  assert(typeof wasmExports['emscripten_stack_get_base'] != 'undefined', 'missing Wasm export: emscripten_stack_get_base');
  assert(typeof wasmExports['emscripten_builtin_memalign'] != 'undefined', 'missing Wasm export: emscripten_builtin_memalign');
  assert(typeof wasmExports['memalign'] != 'undefined', 'missing Wasm export: memalign');
  assert(typeof wasmExports['__trap'] != 'undefined', 'missing Wasm export: __trap');
  assert(typeof wasmExports['emscripten_stack_init'] != 'undefined', 'missing Wasm export: emscripten_stack_init');
  assert(typeof wasmExports['emscripten_stack_get_free'] != 'undefined', 'missing Wasm export: emscripten_stack_get_free');
  assert(typeof wasmExports['_emscripten_stack_restore'] != 'undefined', 'missing Wasm export: _emscripten_stack_restore');
  assert(typeof wasmExports['_emscripten_stack_alloc'] != 'undefined', 'missing Wasm export: _emscripten_stack_alloc');
  assert(typeof wasmExports['emscripten_stack_get_current'] != 'undefined', 'missing Wasm export: emscripten_stack_get_current');
  assert(typeof wasmExports['__cxa_decrement_exception_refcount'] != 'undefined', 'missing Wasm export: __cxa_decrement_exception_refcount');
  assert(typeof wasmExports['__cxa_increment_exception_refcount'] != 'undefined', 'missing Wasm export: __cxa_increment_exception_refcount');
  assert(typeof wasmExports['__thrown_object_from_unwind_exception'] != 'undefined', 'missing Wasm export: __thrown_object_from_unwind_exception');
  assert(typeof wasmExports['__get_exception_message'] != 'undefined', 'missing Wasm export: __get_exception_message');
  assert(typeof wasmExports['memory'] != 'undefined', 'missing Wasm export: memory');
  assert(typeof wasmExports['__indirect_function_table'] != 'undefined', 'missing Wasm export: __indirect_function_table');
  assert(typeof wasmExports['__cpp_exception'] != 'undefined', 'missing Wasm export: __cpp_exception');
  _bicore_adetail_image = Module['_bicore_adetail_image'] = createExportWrapper('bicore_adetail_image', wasmExports['bicore_adetail_image'], 6);
  _bicore_ggml_backend_graph_copy = Module['_bicore_ggml_backend_graph_copy'] = createExportWrapper('bicore_ggml_backend_graph_copy', wasmExports['bicore_ggml_backend_graph_copy'], 3);
  _bicore_ggml_backend_graph_copy_free = Module['_bicore_ggml_backend_graph_copy_free'] = createExportWrapper('bicore_ggml_backend_graph_copy_free', wasmExports['bicore_ggml_backend_graph_copy_free'], 1);
  _bicore_ggml_bf16_to_fp32 = Module['_bicore_ggml_bf16_to_fp32'] = createExportWrapper('bicore_ggml_bf16_to_fp32', wasmExports['bicore_ggml_bf16_to_fp32'], 1);
  _bicore_ggml_fp32_to_bf16 = Module['_bicore_ggml_fp32_to_bf16'] = createExportWrapper('bicore_ggml_fp32_to_bf16', wasmExports['bicore_ggml_fp32_to_bf16'], 2);
  _bicore_ggml_graph_plan = Module['_bicore_ggml_graph_plan'] = createExportWrapper('bicore_ggml_graph_plan', wasmExports['bicore_ggml_graph_plan'], 4);
  _bicore_ggml_init = Module['_bicore_ggml_init'] = createExportWrapper('bicore_ggml_init', wasmExports['bicore_ggml_init'], 1);
  _bicore_ggml_tallocr_new = Module['_bicore_ggml_tallocr_new'] = createExportWrapper('bicore_ggml_tallocr_new', wasmExports['bicore_ggml_tallocr_new'], 2);
  _bicore_ggml_threadpool_params_default = Module['_bicore_ggml_threadpool_params_default'] = createExportWrapper('bicore_ggml_threadpool_params_default', wasmExports['bicore_ggml_threadpool_params_default'], 2);
  _bicore_gguf_init_from_buffer = Module['_bicore_gguf_init_from_buffer'] = createExportWrapper('bicore_gguf_init_from_buffer', wasmExports['bicore_gguf_init_from_buffer'], 3);
  _bicore_gguf_init_from_callback = Module['_bicore_gguf_init_from_callback'] = createExportWrapper('bicore_gguf_init_from_callback', wasmExports['bicore_gguf_init_from_callback'], 5);
  _bicore_gguf_init_from_file = Module['_bicore_gguf_init_from_file'] = createExportWrapper('bicore_gguf_init_from_file', wasmExports['bicore_gguf_init_from_file'], 2);
  _bicore_preprocess_canny = Module['_bicore_preprocess_canny'] = createExportWrapper('bicore_preprocess_canny', wasmExports['bicore_preprocess_canny'], 6);
  _bicore_sd_get_preview_info = Module['_bicore_sd_get_preview_info'] = createExportWrapper('bicore_sd_get_preview_info', wasmExports['bicore_sd_get_preview_info'], 1);
  _bicore_upscale = Module['_bicore_upscale'] = createExportWrapper('bicore_upscale', wasmExports['bicore_upscale'], 4);
  _bicore_abi_version = Module['_bicore_abi_version'] = createExportWrapper('bicore_abi_version', wasmExports['bicore_abi_version'], 0);
  _bicore_pointer_bytes = Module['_bicore_pointer_bytes'] = createExportWrapper('bicore_pointer_bytes', wasmExports['bicore_pointer_bytes'], 0);
  _bicore_schema_hash = Module['_bicore_schema_hash'] = createExportWrapper('bicore_schema_hash', wasmExports['bicore_schema_hash'], 0);
  _bicore_model_io_capabilities = Module['_bicore_model_io_capabilities'] = createExportWrapper('bicore_model_io_capabilities', wasmExports['bicore_model_io_capabilities'], 0);
  _sdc_test_gguf_offset = Module['_sdc_test_gguf_offset'] = createExportWrapper('sdc_test_gguf_offset', wasmExports['sdc_test_gguf_offset'], 1);
  _sdc_test_gguf_value = Module['_sdc_test_gguf_value'] = createExportWrapper('sdc_test_gguf_value', wasmExports['sdc_test_gguf_value'], 1);
  _sdc_test_callbacks = Module['_sdc_test_callbacks'] = createExportWrapper('sdc_test_callbacks', wasmExports['sdc_test_callbacks'], 0);
  _sdc_test_safetensors_offset = Module['_sdc_test_safetensors_offset'] = createExportWrapper('sdc_test_safetensors_offset', wasmExports['sdc_test_safetensors_offset'], 1);
  _sdc_test_safetensors_value = Module['_sdc_test_safetensors_value'] = createExportWrapper('sdc_test_safetensors_value', wasmExports['sdc_test_safetensors_value'], 1);
  _sdc_test_model_tensor_count = Module['_sdc_test_model_tensor_count'] = createExportWrapper('sdc_test_model_tensor_count', wasmExports['sdc_test_model_tensor_count'], 1);
  _sdc_test_gguf_shape = Module['_sdc_test_gguf_shape'] = createExportWrapper('sdc_test_gguf_shape', wasmExports['sdc_test_gguf_shape'], 3);
  _sdc_test_gguf_original_shape_values = Module['_sdc_test_gguf_original_shape_values'] = createExportWrapper('sdc_test_gguf_original_shape_values', wasmExports['sdc_test_gguf_original_shape_values'], 1);
  _ggml_new_tensor_2d = Module['_ggml_new_tensor_2d'] = createExportWrapper('ggml_new_tensor_2d', wasmExports['ggml_new_tensor_2d'], 4);
  _ggml_new_tensor_1d = Module['_ggml_new_tensor_1d'] = createExportWrapper('ggml_new_tensor_1d', wasmExports['ggml_new_tensor_1d'], 3);
  _ggml_set_f32 = Module['_ggml_set_f32'] = createExportWrapper('ggml_set_f32', wasmExports['ggml_set_f32'], 2);
  _ggml_mul_mat = Module['_ggml_mul_mat'] = createExportWrapper('ggml_mul_mat', wasmExports['ggml_mul_mat'], 3);
  _ggml_new_graph = Module['_ggml_new_graph'] = createExportWrapper('ggml_new_graph', wasmExports['ggml_new_graph'], 1);
  _ggml_build_forward_expand = Module['_ggml_build_forward_expand'] = createExportWrapper('ggml_build_forward_expand', wasmExports['ggml_build_forward_expand'], 2);
  _ggml_graph_compute_with_ctx = Module['_ggml_graph_compute_with_ctx'] = createExportWrapper('ggml_graph_compute_with_ctx', wasmExports['ggml_graph_compute_with_ctx'], 3);
  _ggml_free = Module['_ggml_free'] = createExportWrapper('ggml_free', wasmExports['ggml_free'], 1);
  _sdc_test_qwen_timestep = Module['_sdc_test_qwen_timestep'] = createExportWrapper('sdc_test_qwen_timestep', wasmExports['sdc_test_qwen_timestep'], 1);
  _ggml_backend_cpu_init = Module['_ggml_backend_cpu_init'] = createExportWrapper('ggml_backend_cpu_init', wasmExports['ggml_backend_cpu_init'], 0);
  _ggml_backend_init_by_name = Module['_ggml_backend_init_by_name'] = createExportWrapper('ggml_backend_init_by_name', wasmExports['ggml_backend_init_by_name'], 2);
  _ggml_backend_free = Module['_ggml_backend_free'] = createExportWrapper('ggml_backend_free', wasmExports['ggml_backend_free'], 1);
  _ggml_backend_is_cpu = Module['_ggml_backend_is_cpu'] = createExportWrapper('ggml_backend_is_cpu', wasmExports['ggml_backend_is_cpu'], 1);
  _ggml_backend_cpu_set_n_threads = Module['_ggml_backend_cpu_set_n_threads'] = createExportWrapper('ggml_backend_cpu_set_n_threads', wasmExports['ggml_backend_cpu_set_n_threads'], 2);
  _ggml_backend_alloc_ctx_tensors = Module['_ggml_backend_alloc_ctx_tensors'] = createExportWrapper('ggml_backend_alloc_ctx_tensors', wasmExports['ggml_backend_alloc_ctx_tensors'], 2);
  _ggml_backend_buffer_set_usage = Module['_ggml_backend_buffer_set_usage'] = createExportWrapper('ggml_backend_buffer_set_usage', wasmExports['ggml_backend_buffer_set_usage'], 2);
  _ggml_view_2d = Module['_ggml_view_2d'] = createExportWrapper('ggml_view_2d', wasmExports['ggml_view_2d'], 6);
  _ggml_get_rows = Module['_ggml_get_rows'] = createExportWrapper('ggml_get_rows', wasmExports['ggml_get_rows'], 3);
  _ggml_add = Module['_ggml_add'] = createExportWrapper('ggml_add', wasmExports['ggml_add'], 3);
  _ggml_new_graph_custom = Module['_ggml_new_graph_custom'] = createExportWrapper('ggml_new_graph_custom', wasmExports['ggml_new_graph_custom'], 3);
  _ggml_backend_supports_op = Module['_ggml_backend_supports_op'] = createExportWrapper('ggml_backend_supports_op', wasmExports['ggml_backend_supports_op'], 2);
  _ggml_backend_buffer_free = Module['_ggml_backend_buffer_free'] = createExportWrapper('ggml_backend_buffer_free', wasmExports['ggml_backend_buffer_free'], 1);
  _ggml_backend_tensor_set = Module['_ggml_backend_tensor_set'] = createExportWrapper('ggml_backend_tensor_set', wasmExports['ggml_backend_tensor_set'], 4);
  _ggml_set_input = Module['_ggml_set_input'] = createExportWrapper('ggml_set_input', wasmExports['ggml_set_input'], 1);
  _ggml_set_output = Module['_ggml_set_output'] = createExportWrapper('ggml_set_output', wasmExports['ggml_set_output'], 1);
  _ggml_graph_n_nodes = Module['_ggml_graph_n_nodes'] = createExportWrapper('ggml_graph_n_nodes', wasmExports['ggml_graph_n_nodes'], 1);
  _ggml_graph_node = Module['_ggml_graph_node'] = createExportWrapper('ggml_graph_node', wasmExports['ggml_graph_node'], 2);
  _ggml_get_unary_op = Module['_ggml_get_unary_op'] = createExportWrapper('ggml_get_unary_op', wasmExports['ggml_get_unary_op'], 1);
  _ggml_backend_sched_get_tensor_backend = Module['_ggml_backend_sched_get_tensor_backend'] = createExportWrapper('ggml_backend_sched_get_tensor_backend', wasmExports['ggml_backend_sched_get_tensor_backend'], 2);
  _ggml_backend_buffer_get_type = Module['_ggml_backend_buffer_get_type'] = createExportWrapper('ggml_backend_buffer_get_type', wasmExports['ggml_backend_buffer_get_type'], 1);
  _ggml_backend_supports_buft = Module['_ggml_backend_supports_buft'] = createExportWrapper('ggml_backend_supports_buft', wasmExports['ggml_backend_supports_buft'], 2);
  _ggml_backend_sched_graph_compute = Module['_ggml_backend_sched_graph_compute'] = createExportWrapper('ggml_backend_sched_graph_compute', wasmExports['ggml_backend_sched_graph_compute'], 2);
  _ggml_backend_graph_compute = Module['_ggml_backend_graph_compute'] = createExportWrapper('ggml_backend_graph_compute', wasmExports['ggml_backend_graph_compute'], 2);
  _ggml_backend_tensor_get = Module['_ggml_backend_tensor_get'] = createExportWrapper('ggml_backend_tensor_get', wasmExports['ggml_backend_tensor_get'], 4);
  _ggml_fp32_to_fp16 = Module['_ggml_fp32_to_fp16'] = createExportWrapper('ggml_fp32_to_fp16', wasmExports['ggml_fp32_to_fp16'], 1);
  _ggml_set_name = Module['_ggml_set_name'] = createExportWrapper('ggml_set_name', wasmExports['ggml_set_name'], 2);
  _ggml_silu = Module['_ggml_silu'] = createExportWrapper('ggml_silu', wasmExports['ggml_silu'], 2);
  _ggml_backend_buffer_get_size = Module['_ggml_backend_buffer_get_size'] = createExportWrapper('ggml_backend_buffer_get_size', wasmExports['ggml_backend_buffer_get_size'], 1);
  _ggml_backend_buffer_get_usage = Module['_ggml_backend_buffer_get_usage'] = createExportWrapper('ggml_backend_buffer_get_usage', wasmExports['ggml_backend_buffer_get_usage'], 1);
  _ggml_backend_sched_set_tensor_backend = Module['_ggml_backend_sched_set_tensor_backend'] = createExportWrapper('ggml_backend_sched_set_tensor_backend', wasmExports['ggml_backend_sched_set_tensor_backend'], 3);
  _ggml_blck_size = Module['_ggml_blck_size'] = createExportWrapper('ggml_blck_size', wasmExports['ggml_blck_size'], 1);
  _ggml_mul = Module['_ggml_mul'] = createExportWrapper('ggml_mul', wasmExports['ggml_mul'], 3);
  _ggml_add_inplace = Module['_ggml_add_inplace'] = createExportWrapper('ggml_add_inplace', wasmExports['ggml_add_inplace'], 3);
  _sdc_test_bf16_weights = Module['_sdc_test_bf16_weights'] = createExportWrapper('sdc_test_bf16_weights', wasmExports['sdc_test_bf16_weights'], 1);
  _sd_ctx_params_init = Module['_sd_ctx_params_init'] = createExportWrapper('sd_ctx_params_init', wasmExports['sd_ctx_params_init'], 1);
  _ggml_nbytes = Module['_ggml_nbytes'] = createExportWrapper('ggml_nbytes', wasmExports['ggml_nbytes'], 1);
  _ggml_fp32_to_bf16_row = Module['_ggml_fp32_to_bf16_row'] = createExportWrapper('ggml_fp32_to_bf16_row', wasmExports['ggml_fp32_to_bf16_row'], 3);
  _gguf_init_empty = Module['_gguf_init_empty'] = createExportWrapper('gguf_init_empty', wasmExports['gguf_init_empty'], 0);
  _gguf_add_tensor = Module['_gguf_add_tensor'] = createExportWrapper('gguf_add_tensor', wasmExports['gguf_add_tensor'], 2);
  _gguf_write_to_file = Module['_gguf_write_to_file'] = createExportWrapper('gguf_write_to_file', wasmExports['gguf_write_to_file'], 3);
  _gguf_free = Module['_gguf_free'] = createExportWrapper('gguf_free', wasmExports['gguf_free'], 1);
  _ggml_type_size = Module['_ggml_type_size'] = createExportWrapper('ggml_type_size', wasmExports['ggml_type_size'], 1);
  _ggml_row_size = Module['_ggml_row_size'] = createExportWrapper('ggml_row_size', wasmExports['ggml_row_size'], 2);
  _ggml_is_contiguous = Module['_ggml_is_contiguous'] = createExportWrapper('ggml_is_contiguous', wasmExports['ggml_is_contiguous'], 1);
  _ggml_backend_get_device = Module['_ggml_backend_get_device'] = createExportWrapper('ggml_backend_get_device', wasmExports['ggml_backend_get_device'], 1);
  _ggml_backend_dev_type = Module['_ggml_backend_dev_type'] = createExportWrapper('ggml_backend_dev_type', wasmExports['ggml_backend_dev_type'], 1);
  _ggml_backend_buffer_is_host = Module['_ggml_backend_buffer_is_host'] = createExportWrapper('ggml_backend_buffer_is_host', wasmExports['ggml_backend_buffer_is_host'], 1);
  _ggml_get_tensor = Module['_ggml_get_tensor'] = createExportWrapper('ggml_get_tensor', wasmExports['ggml_get_tensor'], 2);
  _ggml_new_tensor = Module['_ggml_new_tensor'] = createExportWrapper('ggml_new_tensor', wasmExports['ggml_new_tensor'], 4);
  _ggml_nelements = Module['_ggml_nelements'] = createExportWrapper('ggml_nelements', wasmExports['ggml_nelements'], 1);
  _ggml_view_3d = Module['_ggml_view_3d'] = createExportWrapper('ggml_view_3d', wasmExports['ggml_view_3d'], 8);
  _ggml_new_tensor_3d = Module['_ggml_new_tensor_3d'] = createExportWrapper('ggml_new_tensor_3d', wasmExports['ggml_new_tensor_3d'], 5);
  _ggml_mul_mat_id = Module['_ggml_mul_mat_id'] = createExportWrapper('ggml_mul_mat_id', wasmExports['ggml_mul_mat_id'], 4);
  _ggml_backend_synchronize = Module['_ggml_backend_synchronize'] = createExportWrapper('ggml_backend_synchronize', wasmExports['ggml_backend_synchronize'], 1);
  _sdc_test_graph_walk = Module['_sdc_test_graph_walk'] = createExportWrapper('sdc_test_graph_walk', wasmExports['sdc_test_graph_walk'], 0);
  _ggml_scale = Module['_ggml_scale'] = createExportWrapper('ggml_scale', wasmExports['ggml_scale'], 3);
  _ggml_build_forward_select = Module['_ggml_build_forward_select'] = createExportWrapper('ggml_build_forward_select', wasmExports['ggml_build_forward_select'], 4);
  _ggml_set_param = Module['_ggml_set_param'] = createExportWrapper('ggml_set_param', wasmExports['ggml_set_param'], 1);
  _ggml_tensor_overhead = Module['_ggml_tensor_overhead'] = createExportWrapper('ggml_tensor_overhead', wasmExports['ggml_tensor_overhead'], 0);
  _ggml_graph_overhead_custom = Module['_ggml_graph_overhead_custom'] = createExportWrapper('ggml_graph_overhead_custom', wasmExports['ggml_graph_overhead_custom'], 2);
  _sdc_test_conv3d_bias = Module['_sdc_test_conv3d_bias'] = createExportWrapper('sdc_test_conv3d_bias', wasmExports['sdc_test_conv3d_bias'], 1);
  _ggml_new_tensor_4d = Module['_ggml_new_tensor_4d'] = createExportWrapper('ggml_new_tensor_4d', wasmExports['ggml_new_tensor_4d'], 6);
  _sdc_test_webgpu_performance = Module['_sdc_test_webgpu_performance'] = createExportWrapper('sdc_test_webgpu_performance', wasmExports['sdc_test_webgpu_performance'], 1);
  _ggml_reshape_1d = Module['_ggml_reshape_1d'] = createExportWrapper('ggml_reshape_1d', wasmExports['ggml_reshape_1d'], 3);
  _ggml_concat = Module['_ggml_concat'] = createExportWrapper('ggml_concat', wasmExports['ggml_concat'], 4);
  _ggml_scale_bias = Module['_ggml_scale_bias'] = createExportWrapper('ggml_scale_bias', wasmExports['ggml_scale_bias'], 4);
  _ggml_set_inplace = Module['_ggml_set_inplace'] = createExportWrapper('ggml_set_inplace', wasmExports['ggml_set_inplace'], 7);
  _ggml_soft_max_ext_inplace = Module['_ggml_soft_max_ext_inplace'] = createExportWrapper('ggml_soft_max_ext_inplace', wasmExports['ggml_soft_max_ext_inplace'], 5);
  _ggml_soft_max_ext = Module['_ggml_soft_max_ext'] = createExportWrapper('ggml_soft_max_ext', wasmExports['ggml_soft_max_ext'], 5);
  _ggml_soft_max_add_sinks = Module['_ggml_soft_max_add_sinks'] = createExportWrapper('ggml_soft_max_add_sinks', wasmExports['ggml_soft_max_add_sinks'], 2);
  _ggml_permute = Module['_ggml_permute'] = createExportWrapper('ggml_permute', wasmExports['ggml_permute'], 6);
  _ggml_cont = Module['_ggml_cont'] = createExportWrapper('ggml_cont', wasmExports['ggml_cont'], 2);
  _ggml_norm_inplace = Module['_ggml_norm_inplace'] = createExportWrapper('ggml_norm_inplace', wasmExports['ggml_norm_inplace'], 3);
  _ggml_norm = Module['_ggml_norm'] = createExportWrapper('ggml_norm', wasmExports['ggml_norm'], 3);
  _ggml_rms_norm_inplace = Module['_ggml_rms_norm_inplace'] = createExportWrapper('ggml_rms_norm_inplace', wasmExports['ggml_rms_norm_inplace'], 3);
  _ggml_rms_norm = Module['_ggml_rms_norm'] = createExportWrapper('ggml_rms_norm', wasmExports['ggml_rms_norm'], 3);
  _ggml_gallocr_free = Module['_ggml_gallocr_free'] = createExportWrapper('ggml_gallocr_free', wasmExports['ggml_gallocr_free'], 1);
  _ggml_backend_get_default_buffer_type = Module['_ggml_backend_get_default_buffer_type'] = createExportWrapper('ggml_backend_get_default_buffer_type', wasmExports['ggml_backend_get_default_buffer_type'], 1);
  _ggml_gallocr_new = Module['_ggml_gallocr_new'] = createExportWrapper('ggml_gallocr_new', wasmExports['ggml_gallocr_new'], 1);
  _ggml_gallocr_alloc_graph = Module['_ggml_gallocr_alloc_graph'] = createExportWrapper('ggml_gallocr_alloc_graph', wasmExports['ggml_gallocr_alloc_graph'], 2);
  _ggml_tanh = Module['_ggml_tanh'] = createExportWrapper('ggml_tanh', wasmExports['ggml_tanh'], 2);
  _ggml_is_contiguous_1 = Module['_ggml_is_contiguous_1'] = createExportWrapper('ggml_is_contiguous_1', wasmExports['ggml_is_contiguous_1'], 1);
  _ggml_are_same_shape = Module['_ggml_are_same_shape'] = createExportWrapper('ggml_are_same_shape', wasmExports['ggml_are_same_shape'], 2);
  _ggml_swiglu_split = Module['_ggml_swiglu_split'] = createExportWrapper('ggml_swiglu_split', wasmExports['ggml_swiglu_split'], 3);
  _ggml_swiglu = Module['_ggml_swiglu'] = createExportWrapper('ggml_swiglu', wasmExports['ggml_swiglu'], 2);
  _ggml_backend_dev_backend_reg = Module['_ggml_backend_dev_backend_reg'] = createExportWrapper('ggml_backend_dev_backend_reg', wasmExports['ggml_backend_dev_backend_reg'], 1);
  _ggml_backend_reg_dev_count = Module['_ggml_backend_reg_dev_count'] = createExportWrapper('ggml_backend_reg_dev_count', wasmExports['ggml_backend_reg_dev_count'], 1);
  _ggml_backend_reg_dev_get = Module['_ggml_backend_reg_dev_get'] = createExportWrapper('ggml_backend_reg_dev_get', wasmExports['ggml_backend_reg_dev_get'], 2);
  _ggml_reshape_4d = Module['_ggml_reshape_4d'] = createExportWrapper('ggml_reshape_4d', wasmExports['ggml_reshape_4d'], 6);
  _ggml_repeat = Module['_ggml_repeat'] = createExportWrapper('ggml_repeat', wasmExports['ggml_repeat'], 3);
  _ggml_reshape_3d = Module['_ggml_reshape_3d'] = createExportWrapper('ggml_reshape_3d', wasmExports['ggml_reshape_3d'], 5);
  _convert_with_components = Module['_convert_with_components'] = createExportWrapper('convert_with_components', wasmExports['convert_with_components'], 13);
  _convert = Module['_convert'] = createExportWrapper('convert', wasmExports['convert'], 6);
  _ggml_backend_sched_free = Module['_ggml_backend_sched_free'] = createExportWrapper('ggml_backend_sched_free', wasmExports['ggml_backend_sched_free'], 1);
  _ggml_backend_sched_synchronize = Module['_ggml_backend_sched_synchronize'] = createExportWrapper('ggml_backend_sched_synchronize', wasmExports['ggml_backend_sched_synchronize'], 1);
  _ggml_backend_name = Module['_ggml_backend_name'] = createExportWrapper('ggml_backend_name', wasmExports['ggml_backend_name'], 1);
  _ggml_backend_sched_new = Module['_ggml_backend_sched_new'] = createExportWrapper('ggml_backend_sched_new', wasmExports['ggml_backend_sched_new'], 6);
  _ggml_backend_dev_host_buffer_type = Module['_ggml_backend_dev_host_buffer_type'] = createExportWrapper('ggml_backend_dev_host_buffer_type', wasmExports['ggml_backend_dev_host_buffer_type'], 1);
  _ggml_backend_sched_get_buffer_size = Module['_ggml_backend_sched_get_buffer_size'] = createExportWrapper('ggml_backend_sched_get_buffer_size', wasmExports['ggml_backend_sched_get_buffer_size'], 2);
  _ggml_backend_reg_name = Module['_ggml_backend_reg_name'] = createExportWrapper('ggml_backend_reg_name', wasmExports['ggml_backend_reg_name'], 1);
  _ggml_backend_buft_get_device = Module['_ggml_backend_buft_get_device'] = createExportWrapper('ggml_backend_buft_get_device', wasmExports['ggml_backend_buft_get_device'], 1);
  _ggml_backend_sched_reset = Module['_ggml_backend_sched_reset'] = createExportWrapper('ggml_backend_sched_reset', wasmExports['ggml_backend_sched_reset'], 1);
  _ggml_backend_sched_alloc_graph = Module['_ggml_backend_sched_alloc_graph'] = createExportWrapper('ggml_backend_sched_alloc_graph', wasmExports['ggml_backend_sched_alloc_graph'], 2);
  _ggml_get_glu_op = Module['_ggml_get_glu_op'] = createExportWrapper('ggml_get_glu_op', wasmExports['ggml_get_glu_op'], 1);
  _ggml_backend_sched_reserve_size = Module['_ggml_backend_sched_reserve_size'] = createExportWrapper('ggml_backend_sched_reserve_size', wasmExports['ggml_backend_sched_reserve_size'], 3);
  _ggml_backend_alloc_buffer = Module['_ggml_backend_alloc_buffer'] = createExportWrapper('ggml_backend_alloc_buffer', wasmExports['ggml_backend_alloc_buffer'], 2);
  _ggml_dup_tensor = Module['_ggml_dup_tensor'] = createExportWrapper('ggml_dup_tensor', wasmExports['ggml_dup_tensor'], 2);
  _ggml_op_name = Module['_ggml_op_name'] = createExportWrapper('ggml_op_name', wasmExports['ggml_op_name'], 1);
  _ggml_graph_clear = Module['_ggml_graph_clear'] = createExportWrapper('ggml_graph_clear', wasmExports['ggml_graph_clear'], 1);
  _ggml_graph_add_node = Module['_ggml_graph_add_node'] = createExportWrapper('ggml_graph_add_node', wasmExports['ggml_graph_add_node'], 2);
  _ggml_backend_graph_compute_async = Module['_ggml_backend_graph_compute_async'] = createExportWrapper('ggml_backend_graph_compute_async', wasmExports['ggml_backend_graph_compute_async'], 2);
  _ggml_backend_dev_buffer_from_host_ptr = Module['_ggml_backend_dev_buffer_from_host_ptr'] = createExportWrapper('ggml_backend_dev_buffer_from_host_ptr', wasmExports['ggml_backend_dev_buffer_from_host_ptr'], 4);
  _ggml_view_4d = Module['_ggml_view_4d'] = createExportWrapper('ggml_view_4d', wasmExports['ggml_view_4d'], 10);
  _ggml_swiglu_swapped = Module['_ggml_swiglu_swapped'] = createExportWrapper('ggml_swiglu_swapped', wasmExports['ggml_swiglu_swapped'], 2);
  _ggml_sigmoid = Module['_ggml_sigmoid'] = createExportWrapper('ggml_sigmoid', wasmExports['ggml_sigmoid'], 2);
  _ggml_scale_inplace = Module['_ggml_scale_inplace'] = createExportWrapper('ggml_scale_inplace', wasmExports['ggml_scale_inplace'], 3);
  _ggml_gelu_inplace = Module['_ggml_gelu_inplace'] = createExportWrapper('ggml_gelu_inplace', wasmExports['ggml_gelu_inplace'], 2);
  _ggml_gelu = Module['_ggml_gelu'] = createExportWrapper('ggml_gelu', wasmExports['ggml_gelu'], 2);
  _ggml_gelu_quick_inplace = Module['_ggml_gelu_quick_inplace'] = createExportWrapper('ggml_gelu_quick_inplace', wasmExports['ggml_gelu_quick_inplace'], 2);
  _ggml_gelu_quick = Module['_ggml_gelu_quick'] = createExportWrapper('ggml_gelu_quick', wasmExports['ggml_gelu_quick'], 2);
  _ggml_reshape_2d = Module['_ggml_reshape_2d'] = createExportWrapper('ggml_reshape_2d', wasmExports['ggml_reshape_2d'], 4);
  _ggml_prec_set_acc = Module['_ggml_prec_set_acc'] = createExportWrapper('ggml_prec_set_acc', wasmExports['ggml_prec_set_acc'], 2);
  _ggml_pad_ext_circular = Module['_ggml_pad_ext_circular'] = createExportWrapper('ggml_pad_ext_circular', wasmExports['ggml_pad_ext_circular'], 10);
  _ggml_pad_ext = Module['_ggml_pad_ext'] = createExportWrapper('ggml_pad_ext', wasmExports['ggml_pad_ext'], 10);
  _ggml_roll = Module['_ggml_roll'] = createExportWrapper('ggml_roll', wasmExports['ggml_roll'], 6);
  _ggml_is_vector = Module['_ggml_is_vector'] = createExportWrapper('ggml_is_vector', wasmExports['ggml_is_vector'], 1);
  _ggml_cast = Module['_ggml_cast'] = createExportWrapper('ggml_cast', wasmExports['ggml_cast'], 3);
  _ggml_conv_1d = Module['_ggml_conv_1d'] = createExportWrapper('ggml_conv_1d', wasmExports['ggml_conv_1d'], 6);
  _ggml_im2col = Module['_ggml_im2col'] = createExportWrapper('ggml_im2col', wasmExports['ggml_im2col'], 11);
  _ggml_n_dims = Module['_ggml_n_dims'] = createExportWrapper('ggml_n_dims', wasmExports['ggml_n_dims'], 1);
  _ggml_conv_2d_direct = Module['_ggml_conv_2d_direct'] = createExportWrapper('ggml_conv_2d_direct', wasmExports['ggml_conv_2d_direct'], 9);
  _ggml_conv_2d = Module['_ggml_conv_2d'] = createExportWrapper('ggml_conv_2d', wasmExports['ggml_conv_2d'], 9);
  _ggml_conv_3d_direct = Module['_ggml_conv_3d_direct'] = createExportWrapper('ggml_conv_3d_direct', wasmExports['ggml_conv_3d_direct'], 15);
  _ggml_im2col_3d = Module['_ggml_im2col_3d'] = createExportWrapper('ggml_im2col_3d', wasmExports['ggml_im2col_3d'], 14);
  _ggml_conv_3d = Module['_ggml_conv_3d'] = createExportWrapper('ggml_conv_3d', wasmExports['ggml_conv_3d'], 13);
  _ggml_repeat_4d = Module['_ggml_repeat_4d'] = createExportWrapper('ggml_repeat_4d', wasmExports['ggml_repeat_4d'], 6);
  _ggml_is_transposed = Module['_ggml_is_transposed'] = createExportWrapper('ggml_is_transposed', wasmExports['ggml_is_transposed'], 1);
  _ggml_reshape = Module['_ggml_reshape'] = createExportWrapper('ggml_reshape', wasmExports['ggml_reshape'], 3);
  _ggml_pad = Module['_ggml_pad'] = createExportWrapper('ggml_pad', wasmExports['ggml_pad'], 6);
  _ggml_flash_attn_ext = Module['_ggml_flash_attn_ext'] = createExportWrapper('ggml_flash_attn_ext', wasmExports['ggml_flash_attn_ext'], 8);
  _ggml_flash_attn_ext_add_sinks = Module['_ggml_flash_attn_ext_add_sinks'] = createExportWrapper('ggml_flash_attn_ext_add_sinks', wasmExports['ggml_flash_attn_ext_add_sinks'], 2);
  _ggml_soft_max = Module['_ggml_soft_max'] = createExportWrapper('ggml_soft_max', wasmExports['ggml_soft_max'], 2);
  _ggml_soft_max_inplace = Module['_ggml_soft_max_inplace'] = createExportWrapper('ggml_soft_max_inplace', wasmExports['ggml_soft_max_inplace'], 2);
  _ggml_mul_inplace = Module['_ggml_mul_inplace'] = createExportWrapper('ggml_mul_inplace', wasmExports['ggml_mul_inplace'], 3);
  _ggml_group_norm = Module['_ggml_group_norm'] = createExportWrapper('ggml_group_norm', wasmExports['ggml_group_norm'], 4);
  _ggml_timestep_embedding = Module['_ggml_timestep_embedding'] = createExportWrapper('ggml_timestep_embedding', wasmExports['ggml_timestep_embedding'], 4);
  _ggml_sub = Module['_ggml_sub'] = createExportWrapper('ggml_sub', wasmExports['ggml_sub'], 3);
  _ggml_custom_4d = Module['_ggml_custom_4d'] = createExportWrapper('ggml_custom_4d', wasmExports['ggml_custom_4d'], 11);
  _ggml_conv_2d_dw_direct = Module['_ggml_conv_2d_dw_direct'] = createExportWrapper('ggml_conv_2d_dw_direct', wasmExports['ggml_conv_2d_dw_direct'], 9);
  _ggml_conv_2d_dw = Module['_ggml_conv_2d_dw'] = createExportWrapper('ggml_conv_2d_dw', wasmExports['ggml_conv_2d_dw'], 9);
  _ggml_view_1d = Module['_ggml_view_1d'] = createExportWrapper('ggml_view_1d', wasmExports['ggml_view_1d'], 4);
  _sd_add_rpc_servers = Module['_sd_add_rpc_servers'] = createExportWrapper('sd_add_rpc_servers', wasmExports['sd_add_rpc_servers'], 1);
  _ggml_unravel_index = Module['_ggml_unravel_index'] = createExportWrapper('ggml_unravel_index', wasmExports['ggml_unravel_index'], 6);
  _ggml_backend_reg_by_name = Module['_ggml_backend_reg_by_name'] = createExportWrapper('ggml_backend_reg_by_name', wasmExports['ggml_backend_reg_by_name'], 1);
  _ggml_backend_load_all = Module['_ggml_backend_load_all'] = createExportWrapper('ggml_backend_load_all', wasmExports['ggml_backend_load_all'], 0);
  _ggml_backend_reg_get_proc_address = Module['_ggml_backend_reg_get_proc_address'] = createExportWrapper('ggml_backend_reg_get_proc_address', wasmExports['ggml_backend_reg_get_proc_address'], 2);
  _ggml_backend_register = Module['_ggml_backend_register'] = createExportWrapper('ggml_backend_register', wasmExports['ggml_backend_register'], 1);
  _ggml_backend_dev_name = Module['_ggml_backend_dev_name'] = createExportWrapper('ggml_backend_dev_name', wasmExports['ggml_backend_dev_name'], 1);
  _ggml_backend_dev_count = Module['_ggml_backend_dev_count'] = createExportWrapper('ggml_backend_dev_count', wasmExports['ggml_backend_dev_count'], 0);
  _ggml_backend_dev_get = Module['_ggml_backend_dev_get'] = createExportWrapper('ggml_backend_dev_get', wasmExports['ggml_backend_dev_get'], 1);
  _ggml_backend_dev_by_type = Module['_ggml_backend_dev_by_type'] = createExportWrapper('ggml_backend_dev_by_type', wasmExports['ggml_backend_dev_by_type'], 1);
  _ggml_backend_init_by_type = Module['_ggml_backend_init_by_type'] = createExportWrapper('ggml_backend_init_by_type', wasmExports['ggml_backend_init_by_type'], 2);
  _sd_get_system_info = Module['_sd_get_system_info'] = createExportWrapper('sd_get_system_info', wasmExports['sd_get_system_info'], 0);
  _ggml_backend_dev_get_props = Module['_ggml_backend_dev_get_props'] = createExportWrapper('ggml_backend_dev_get_props', wasmExports['ggml_backend_dev_get_props'], 2);
  _ggml_backend_init_best = Module['_ggml_backend_init_best'] = createExportWrapper('ggml_backend_init_best', wasmExports['ggml_backend_init_best'], 0);
  _ggml_backend_dev_init = Module['_ggml_backend_dev_init'] = createExportWrapper('ggml_backend_dev_init', wasmExports['ggml_backend_dev_init'], 2);
  _ggml_backend_tensor_get_async = Module['_ggml_backend_tensor_get_async'] = createExportWrapper('ggml_backend_tensor_get_async', wasmExports['ggml_backend_tensor_get_async'], 5);
  _ggml_fp16_to_fp32 = Module['_ggml_fp16_to_fp32'] = createExportWrapper('ggml_fp16_to_fp32', wasmExports['ggml_fp16_to_fp32'], 1);
  _ggml_backend_dev_memory = Module['_ggml_backend_dev_memory'] = createExportWrapper('ggml_backend_dev_memory', wasmExports['ggml_backend_dev_memory'], 3);
  _ggml_gallocr_reserve_n_size = Module['_ggml_gallocr_reserve_n_size'] = createExportWrapper('ggml_gallocr_reserve_n_size', wasmExports['ggml_gallocr_reserve_n_size'], 5);
  _ggml_time_ms = Module['_ggml_time_ms'] = createExportWrapper('ggml_time_ms', wasmExports['ggml_time_ms'], 0);
  _ggml_backend_tensor_copy_async = Module['_ggml_backend_tensor_copy_async'] = createExportWrapper('ggml_backend_tensor_copy_async', wasmExports['ggml_backend_tensor_copy_async'], 4);
  _ggml_backend_tensor_copy = Module['_ggml_backend_tensor_copy'] = createExportWrapper('ggml_backend_tensor_copy', wasmExports['ggml_backend_tensor_copy'], 2);
  _ggml_backend_buft_get_alloc_size = Module['_ggml_backend_buft_get_alloc_size'] = createExportWrapper('ggml_backend_buft_get_alloc_size', wasmExports['ggml_backend_buft_get_alloc_size'], 2);
  _ggml_backend_buft_get_alignment = Module['_ggml_backend_buft_get_alignment'] = createExportWrapper('ggml_backend_buft_get_alignment', wasmExports['ggml_backend_buft_get_alignment'], 1);
  _sd_get_num_physical_cores = Module['_sd_get_num_physical_cores'] = createExportWrapper('sd_get_num_physical_cores', wasmExports['sd_get_num_physical_cores'], 0);
  _sd_type_name = Module['_sd_type_name'] = createExportWrapper('sd_type_name', wasmExports['sd_type_name'], 1);
  _fflush = createExportWrapper('fflush', wasmExports['fflush'], 1);
  _sd_set_graph_diagnostics = Module['_sd_set_graph_diagnostics'] = createExportWrapper('sd_set_graph_diagnostics', wasmExports['sd_set_graph_diagnostics'], 1);
  _sd_set_log_callback = Module['_sd_set_log_callback'] = createExportWrapper('sd_set_log_callback', wasmExports['sd_set_log_callback'], 2);
  _sd_set_progress_callback = Module['_sd_set_progress_callback'] = createExportWrapper('sd_set_progress_callback', wasmExports['sd_set_progress_callback'], 2);
  _sd_set_preview_callback = Module['_sd_set_preview_callback'] = createExportWrapper('sd_set_preview_callback', wasmExports['sd_set_preview_callback'], 6);
  _sd_set_backend_eval_callback = Module['_sd_set_backend_eval_callback'] = createExportWrapper('sd_set_backend_eval_callback', wasmExports['sd_set_backend_eval_callback'], 2);
  _malloc = Module['_malloc'] = createExportWrapper('malloc', wasmExports['malloc'], 1);
  _free = Module['_free'] = createExportWrapper('free', wasmExports['free'], 1);
  _sd_list_devices = Module['_sd_list_devices'] = createExportWrapper('sd_list_devices', wasmExports['sd_list_devices'], 2);
  _ggml_backend_dev_description = Module['_ggml_backend_dev_description'] = createExportWrapper('ggml_backend_dev_description', wasmExports['ggml_backend_dev_description'], 1);
  _new_adetailer_ctx = Module['_new_adetailer_ctx'] = createExportWrapper('new_adetailer_ctx', wasmExports['new_adetailer_ctx'], 4);
  _free_adetailer_ctx = Module['_free_adetailer_ctx'] = createExportWrapper('free_adetailer_ctx', wasmExports['free_adetailer_ctx'], 1);
  _ggml_graph_overhead = Module['_ggml_graph_overhead'] = createExportWrapper('ggml_graph_overhead', wasmExports['ggml_graph_overhead'], 0);
  _ggml_get_first_tensor = Module['_ggml_get_first_tensor'] = createExportWrapper('ggml_get_first_tensor', wasmExports['ggml_get_first_tensor'], 1);
  _ggml_get_next_tensor = Module['_ggml_get_next_tensor'] = createExportWrapper('ggml_get_next_tensor', wasmExports['ggml_get_next_tensor'], 2);
  _ggml_backend_buft_get_max_size = Module['_ggml_backend_buft_get_max_size'] = createExportWrapper('ggml_backend_buft_get_max_size', wasmExports['ggml_backend_buft_get_max_size'], 1);
  _ggml_type_name = Module['_ggml_type_name'] = createExportWrapper('ggml_type_name', wasmExports['ggml_type_name'], 1);
  _ggml_get_name = Module['_ggml_get_name'] = createExportWrapper('ggml_get_name', wasmExports['ggml_get_name'], 1);
  _ggml_backend_sched_set_eval_callback = Module['_ggml_backend_sched_set_eval_callback'] = createExportWrapper('ggml_backend_sched_set_eval_callback', wasmExports['ggml_backend_sched_set_eval_callback'], 3);
  _ggml_backend_sched_graph_compute_async = Module['_ggml_backend_sched_graph_compute_async'] = createExportWrapper('ggml_backend_sched_graph_compute_async', wasmExports['ggml_backend_sched_graph_compute_async'], 2);
  _ggml_status_to_string = Module['_ggml_status_to_string'] = createExportWrapper('ggml_status_to_string', wasmExports['ggml_status_to_string'], 1);
  _str_to_sample_method = Module['_str_to_sample_method'] = createExportWrapper('str_to_sample_method', wasmExports['str_to_sample_method'], 1);
  _str_to_scheduler = Module['_str_to_scheduler'] = createExportWrapper('str_to_scheduler', wasmExports['str_to_scheduler'], 1);
  _generate_image = Module['_generate_image'] = createExportWrapper('generate_image', wasmExports['generate_image'], 3);
  _free_sd_image_generation_result = Module['_free_sd_image_generation_result'] = createExportWrapper('free_sd_image_generation_result', wasmExports['free_sd_image_generation_result'], 1);
  _ggml_upscale = Module['_ggml_upscale'] = createExportWrapper('ggml_upscale', wasmExports['ggml_upscale'], 4);
  _ggml_silu_inplace = Module['_ggml_silu_inplace'] = createExportWrapper('ggml_silu_inplace', wasmExports['ggml_silu_inplace'], 2);
  _ggml_pool_2d = Module['_ggml_pool_2d'] = createExportWrapper('ggml_pool_2d', wasmExports['ggml_pool_2d'], 9);
  _sd_control_type_name = Module['_sd_control_type_name'] = createExportWrapper('sd_control_type_name', wasmExports['sd_control_type_name'], 1);
  _sd_sample_method_name = Module['_sd_sample_method_name'] = createExportWrapper('sd_sample_method_name', wasmExports['sd_sample_method_name'], 1);
  _sd_scheduler_name = Module['_sd_scheduler_name'] = createExportWrapper('sd_scheduler_name', wasmExports['sd_scheduler_name'], 1);
  _sd_img_gen_params_init = Module['_sd_img_gen_params_init'] = createExportWrapper('sd_img_gen_params_init', wasmExports['sd_img_gen_params_init'], 1);
  _free_sd_images = Module['_free_sd_images'] = createExportWrapper('free_sd_images', wasmExports['free_sd_images'], 2);
  _free_sd_video_generation_result = Module['_free_sd_video_generation_result'] = createExportWrapper('free_sd_video_generation_result', wasmExports['free_sd_video_generation_result'], 1);
  _free_sd_audio = Module['_free_sd_audio'] = createExportWrapper('free_sd_audio', wasmExports['free_sd_audio'], 1);
  _sd_hires_upscaler_name = Module['_sd_hires_upscaler_name'] = createExportWrapper('sd_hires_upscaler_name', wasmExports['sd_hires_upscaler_name'], 1);
  _ggml_get_type_traits = Module['_ggml_get_type_traits'] = createExportWrapper('ggml_get_type_traits', wasmExports['ggml_get_type_traits'], 1);
  _gguf_write_to_file_ptr = Module['_gguf_write_to_file_ptr'] = createExportWrapper('gguf_write_to_file_ptr', wasmExports['gguf_write_to_file_ptr'], 3);
  _gguf_get_meta_size = Module['_gguf_get_meta_size'] = createExportWrapper('gguf_get_meta_size', wasmExports['gguf_get_meta_size'], 1);
  _gguf_get_tensor_offset = Module['_gguf_get_tensor_offset'] = createExportWrapper('gguf_get_tensor_offset', wasmExports['gguf_get_tensor_offset'], 2);
  _ggml_fp32_to_fp16_row = Module['_ggml_fp32_to_fp16_row'] = createExportWrapper('ggml_fp32_to_fp16_row', wasmExports['ggml_fp32_to_fp16_row'], 3);
  _ggml_quantize_chunk = Module['_ggml_quantize_chunk'] = createExportWrapper('ggml_quantize_chunk', wasmExports['ggml_quantize_chunk'], 7);
  _ggml_fp16_to_fp32_row = Module['_ggml_fp16_to_fp32_row'] = createExportWrapper('ggml_fp16_to_fp32_row', wasmExports['ggml_fp16_to_fp32_row'], 3);
  _ggml_is_quantized = Module['_ggml_is_quantized'] = createExportWrapper('ggml_is_quantized', wasmExports['ggml_is_quantized'], 1);
  _ggml_backend_cpu_buffer_from_ptr = Module['_ggml_backend_cpu_buffer_from_ptr'] = createExportWrapper('ggml_backend_cpu_buffer_from_ptr', wasmExports['ggml_backend_cpu_buffer_from_ptr'], 2);
  _ggml_backend_buffer_get_base = Module['_ggml_backend_buffer_get_base'] = createExportWrapper('ggml_backend_buffer_get_base', wasmExports['ggml_backend_buffer_get_base'], 1);
  _ggml_bf16_to_fp32_row = Module['_ggml_bf16_to_fp32_row'] = createExportWrapper('ggml_bf16_to_fp32_row', wasmExports['ggml_bf16_to_fp32_row'], 3);
  _ggml_backend_get_alignment = Module['_ggml_backend_get_alignment'] = createExportWrapper('ggml_backend_get_alignment', wasmExports['ggml_backend_get_alignment'], 1);
  _ggml_backend_buft_alloc_buffer = Module['_ggml_backend_buft_alloc_buffer'] = createExportWrapper('ggml_backend_buft_alloc_buffer', wasmExports['ggml_backend_buft_alloc_buffer'], 2);
  _ggml_backend_dev_supports_op = Module['_ggml_backend_dev_supports_op'] = createExportWrapper('ggml_backend_dev_supports_op', wasmExports['ggml_backend_dev_supports_op'], 2);
  _ggml_backend_buft_is_host = Module['_ggml_backend_buft_is_host'] = createExportWrapper('ggml_backend_buft_is_host', wasmExports['ggml_backend_buft_is_host'], 1);
  _ggml_backend_buft_name = Module['_ggml_backend_buft_name'] = createExportWrapper('ggml_backend_buft_name', wasmExports['ggml_backend_buft_name'], 1);
  _ggml_backend_alloc_ctx_tensors_from_buft = Module['_ggml_backend_alloc_ctx_tensors_from_buft'] = createExportWrapper('ggml_backend_alloc_ctx_tensors_from_buft', wasmExports['ggml_backend_alloc_ctx_tensors_from_buft'], 2);
  _ggml_backend_dev_buffer_type = Module['_ggml_backend_dev_buffer_type'] = createExportWrapper('ggml_backend_dev_buffer_type', wasmExports['ggml_backend_dev_buffer_type'], 1);
  _ggml_backend_buffer_get_alignment = Module['_ggml_backend_buffer_get_alignment'] = createExportWrapper('ggml_backend_buffer_get_alignment', wasmExports['ggml_backend_buffer_get_alignment'], 1);
  _ggml_backend_buffer_get_alloc_size = Module['_ggml_backend_buffer_get_alloc_size'] = createExportWrapper('ggml_backend_buffer_get_alloc_size', wasmExports['ggml_backend_buffer_get_alloc_size'], 2);
  _ggml_backend_tensor_alloc = Module['_ggml_backend_tensor_alloc'] = createExportWrapper('ggml_backend_tensor_alloc', wasmExports['ggml_backend_tensor_alloc'], 3);
  _ggml_cpy = Module['_ggml_cpy'] = createExportWrapper('ggml_cpy', wasmExports['ggml_cpy'], 3);
  _ggml_transpose = Module['_ggml_transpose'] = createExportWrapper('ggml_transpose', wasmExports['ggml_transpose'], 2);
  _ggml_interpolate = Module['_ggml_interpolate'] = createExportWrapper('ggml_interpolate', wasmExports['ggml_interpolate'], 7);
  _ggml_backend_event_synchronize = Module['_ggml_backend_event_synchronize'] = createExportWrapper('ggml_backend_event_synchronize', wasmExports['ggml_backend_event_synchronize'], 1);
  _ggml_backend_event_free = Module['_ggml_backend_event_free'] = createExportWrapper('ggml_backend_event_free', wasmExports['ggml_backend_event_free'], 1);
  _ggml_backend_tensor_set_async = Module['_ggml_backend_tensor_set_async'] = createExportWrapper('ggml_backend_tensor_set_async', wasmExports['ggml_backend_tensor_set_async'], 5);
  _ggml_backend_event_new = Module['_ggml_backend_event_new'] = createExportWrapper('ggml_backend_event_new', wasmExports['ggml_backend_event_new'], 1);
  _ggml_backend_event_record = Module['_ggml_backend_event_record'] = createExportWrapper('ggml_backend_event_record', wasmExports['ggml_backend_event_record'], 2);
  _ggml_softplus = Module['_ggml_softplus'] = createExportWrapper('ggml_softplus', wasmExports['ggml_softplus'], 2);
  _ggml_exp = Module['_ggml_exp'] = createExportWrapper('ggml_exp', wasmExports['ggml_exp'], 2);
  _ggml_neg = Module['_ggml_neg'] = createExportWrapper('ggml_neg', wasmExports['ggml_neg'], 2);
  _ggml_gated_delta_net = Module['_ggml_gated_delta_net'] = createExportWrapper('ggml_gated_delta_net', wasmExports['ggml_gated_delta_net'], 8);
  _ggml_div = Module['_ggml_div'] = createExportWrapper('ggml_div', wasmExports['ggml_div'], 3);
  _ggml_geglu_split = Module['_ggml_geglu_split'] = createExportWrapper('ggml_geglu_split', wasmExports['ggml_geglu_split'], 3);
  _ggml_gelu_erf = Module['_ggml_gelu_erf'] = createExportWrapper('ggml_gelu_erf', wasmExports['ggml_gelu_erf'], 2);
  _ggml_rope_ext = Module['_ggml_rope_ext'] = createExportWrapper('ggml_rope_ext', wasmExports['ggml_rope_ext'], 13);
  _ggml_rope_multi = Module['_ggml_rope_multi'] = createExportWrapper('ggml_rope_multi', wasmExports['ggml_rope_multi'], 14);
  _ggml_argsort_top_k = Module['_ggml_argsort_top_k'] = createExportWrapper('ggml_argsort_top_k', wasmExports['ggml_argsort_top_k'], 3);
  _ggml_add_id = Module['_ggml_add_id'] = createExportWrapper('ggml_add_id', wasmExports['ggml_add_id'], 4);
  _ggml_swiglu_oai = Module['_ggml_swiglu_oai'] = createExportWrapper('ggml_swiglu_oai', wasmExports['ggml_swiglu_oai'], 5);
  _ggml_sum_rows = Module['_ggml_sum_rows'] = createExportWrapper('ggml_sum_rows', wasmExports['ggml_sum_rows'], 2);
  _ggml_step = Module['_ggml_step'] = createExportWrapper('ggml_step', wasmExports['ggml_step'], 2);
  _ggml_element_size = Module['_ggml_element_size'] = createExportWrapper('ggml_element_size', wasmExports['ggml_element_size'], 1);
  _ggml_l2_norm = Module['_ggml_l2_norm'] = createExportWrapper('ggml_l2_norm', wasmExports['ggml_l2_norm'], 3);
  _ggml_geglu_swapped = Module['_ggml_geglu_swapped'] = createExportWrapper('ggml_geglu_swapped', wasmExports['ggml_geglu_swapped'], 2);
  _ggml_cos = Module['_ggml_cos'] = createExportWrapper('ggml_cos', wasmExports['ggml_cos'], 2);
  _ggml_sin = Module['_ggml_sin'] = createExportWrapper('ggml_sin', wasmExports['ggml_sin'], 2);
  _ggml_sum = Module['_ggml_sum'] = createExportWrapper('ggml_sum', wasmExports['ggml_sum'], 2);
  _ggml_gelu_erf_inplace = Module['_ggml_gelu_erf_inplace'] = createExportWrapper('ggml_gelu_erf_inplace', wasmExports['ggml_gelu_erf_inplace'], 2);
  _ggml_sqrt = Module['_ggml_sqrt'] = createExportWrapper('ggml_sqrt', wasmExports['ggml_sqrt'], 2);
  _ggml_clamp = Module['_ggml_clamp'] = createExportWrapper('ggml_clamp', wasmExports['ggml_clamp'], 4);
  _str_to_sd_type = Module['_str_to_sd_type'] = createExportWrapper('str_to_sd_type', wasmExports['str_to_sd_type'], 1);
  _ggml_argmax = Module['_ggml_argmax'] = createExportWrapper('ggml_argmax', wasmExports['ggml_argmax'], 2);
  _ggml_arange = Module['_ggml_arange'] = createExportWrapper('ggml_arange', wasmExports['ggml_arange'], 4);
  _ggml_tanh_inplace = Module['_ggml_tanh_inplace'] = createExportWrapper('ggml_tanh_inplace', wasmExports['ggml_tanh_inplace'], 2);
  _ggml_relu_inplace = Module['_ggml_relu_inplace'] = createExportWrapper('ggml_relu_inplace', wasmExports['ggml_relu_inplace'], 2);
  _ggml_mean = Module['_ggml_mean'] = createExportWrapper('ggml_mean', wasmExports['ggml_mean'], 2);
  _ggml_set_rows = Module['_ggml_set_rows'] = createExportWrapper('ggml_set_rows', wasmExports['ggml_set_rows'], 4);
  _ggml_conv_transpose_1d = Module['_ggml_conv_transpose_1d'] = createExportWrapper('ggml_conv_transpose_1d', wasmExports['ggml_conv_transpose_1d'], 6);
  _ggml_diag_mask_inf = Module['_ggml_diag_mask_inf'] = createExportWrapper('ggml_diag_mask_inf', wasmExports['ggml_diag_mask_inf'], 3);
  _ggml_conv_1d_dw = Module['_ggml_conv_1d_dw'] = createExportWrapper('ggml_conv_1d_dw', wasmExports['ggml_conv_1d_dw'], 6);
  _ggml_sqr = Module['_ggml_sqr'] = createExportWrapper('ggml_sqr', wasmExports['ggml_sqr'], 2);
  _ggml_log = Module['_ggml_log'] = createExportWrapper('ggml_log', wasmExports['ggml_log'], 2);
  _ggml_log_set = Module['_ggml_log_set'] = createExportWrapper('ggml_log_set', wasmExports['ggml_log_set'], 2);
  _ggml_time_us = Module['_ggml_time_us'] = createExportWrapper('ggml_time_us', wasmExports['ggml_time_us'], 0);
  _sd_video_upscaler_ctx_params_init = Module['_sd_video_upscaler_ctx_params_init'] = createExportWrapper('sd_video_upscaler_ctx_params_init', wasmExports['sd_video_upscaler_ctx_params_init'], 1);
  _sd_video_upscale_params_init = Module['_sd_video_upscale_params_init'] = createExportWrapper('sd_video_upscale_params_init', wasmExports['sd_video_upscale_params_init'], 1);
  _new_video_upscaler_ctx = Module['_new_video_upscaler_ctx'] = createExportWrapper('new_video_upscaler_ctx', wasmExports['new_video_upscaler_ctx'], 1);
  _upscale_video = Module['_upscale_video'] = createExportWrapper('upscale_video', wasmExports['upscale_video'], 3);
  _free_video_upscaler_ctx = Module['_free_video_upscaler_ctx'] = createExportWrapper('free_video_upscaler_ctx', wasmExports['free_video_upscaler_ctx'], 1);
  _load_imatrix = Module['_load_imatrix'] = createExportWrapper('load_imatrix', wasmExports['load_imatrix'], 1);
  _save_imatrix = Module['_save_imatrix'] = createExportWrapper('save_imatrix', wasmExports['save_imatrix'], 1);
  _enable_imatrix_collection = Module['_enable_imatrix_collection'] = createExportWrapper('enable_imatrix_collection', wasmExports['enable_imatrix_collection'], 0);
  _disable_imatrix_collection = Module['_disable_imatrix_collection'] = createExportWrapper('disable_imatrix_collection', wasmExports['disable_imatrix_collection'], 0);
  _sd_rng_type_name = Module['_sd_rng_type_name'] = createExportWrapper('sd_rng_type_name', wasmExports['sd_rng_type_name'], 1);
  _str_to_rng_type = Module['_str_to_rng_type'] = createExportWrapper('str_to_rng_type', wasmExports['str_to_rng_type'], 1);
  _sd_prediction_name = Module['_sd_prediction_name'] = createExportWrapper('sd_prediction_name', wasmExports['sd_prediction_name'], 1);
  _str_to_prediction = Module['_str_to_prediction'] = createExportWrapper('str_to_prediction', wasmExports['str_to_prediction'], 1);
  _sd_preview_name = Module['_sd_preview_name'] = createExportWrapper('sd_preview_name', wasmExports['sd_preview_name'], 1);
  _str_to_preview = Module['_str_to_preview'] = createExportWrapper('str_to_preview', wasmExports['str_to_preview'], 1);
  _sd_lora_apply_mode_name = Module['_sd_lora_apply_mode_name'] = createExportWrapper('sd_lora_apply_mode_name', wasmExports['sd_lora_apply_mode_name'], 1);
  _str_to_lora_apply_mode = Module['_str_to_lora_apply_mode'] = createExportWrapper('str_to_lora_apply_mode', wasmExports['str_to_lora_apply_mode'], 1);
  _str_to_sd_hires_upscaler = Module['_str_to_sd_hires_upscaler'] = createExportWrapper('str_to_sd_hires_upscaler', wasmExports['str_to_sd_hires_upscaler'], 1);
  _str_to_sd_control_type = Module['_str_to_sd_control_type'] = createExportWrapper('str_to_sd_control_type', wasmExports['str_to_sd_control_type'], 1);
  _sd_cache_params_init = Module['_sd_cache_params_init'] = createExportWrapper('sd_cache_params_init', wasmExports['sd_cache_params_init'], 1);
  _sd_hires_params_init = Module['_sd_hires_params_init'] = createExportWrapper('sd_hires_params_init', wasmExports['sd_hires_params_init'], 1);
  _sd_browser_bf16_retention_version = Module['_sd_browser_bf16_retention_version'] = createExportWrapper('sd_browser_bf16_retention_version', wasmExports['sd_browser_bf16_retention_version'], 0);
  _sd_ctx_params_to_str = Module['_sd_ctx_params_to_str'] = createExportWrapper('sd_ctx_params_to_str', wasmExports['sd_ctx_params_to_str'], 1);
  _sd_sample_params_init = Module['_sd_sample_params_init'] = createExportWrapper('sd_sample_params_init', wasmExports['sd_sample_params_init'], 1);
  _sd_sample_params_to_str = Module['_sd_sample_params_to_str'] = createExportWrapper('sd_sample_params_to_str', wasmExports['sd_sample_params_to_str'], 1);
  _sd_img_gen_params_to_str = Module['_sd_img_gen_params_to_str'] = createExportWrapper('sd_img_gen_params_to_str', wasmExports['sd_img_gen_params_to_str'], 1);
  _sd_vid_gen_params_init = Module['_sd_vid_gen_params_init'] = createExportWrapper('sd_vid_gen_params_init', wasmExports['sd_vid_gen_params_init'], 1);
  _sd_set_generation_progress_callback = Module['_sd_set_generation_progress_callback'] = createExportWrapper('sd_set_generation_progress_callback', wasmExports['sd_set_generation_progress_callback'], 3);
  _new_sd_ctx = Module['_new_sd_ctx'] = createExportWrapper('new_sd_ctx', wasmExports['new_sd_ctx'], 1);
  _free_sd_ctx = Module['_free_sd_ctx'] = createExportWrapper('free_sd_ctx', wasmExports['free_sd_ctx'], 1);
  _sd_cancel_generation = Module['_sd_cancel_generation'] = createExportWrapper('sd_cancel_generation', wasmExports['sd_cancel_generation'], 2);
  _sd_ctx_get_runtime_info = Module['_sd_ctx_get_runtime_info'] = createExportWrapper('sd_ctx_get_runtime_info', wasmExports['sd_ctx_get_runtime_info'], 3);
  _sd_ctx_get_memory_info = Module['_sd_ctx_get_memory_info'] = createExportWrapper('sd_ctx_get_memory_info', wasmExports['sd_ctx_get_memory_info'], 3);
  _sd_ctx_get_params = Module['_sd_ctx_get_params'] = createExportWrapper('sd_ctx_get_params', wasmExports['sd_ctx_get_params'], 3);
  _sd_ctx_supports_image_generation = Module['_sd_ctx_supports_image_generation'] = createExportWrapper('sd_ctx_supports_image_generation', wasmExports['sd_ctx_supports_image_generation'], 1);
  _sd_ctx_supports_video_generation = Module['_sd_ctx_supports_video_generation'] = createExportWrapper('sd_ctx_supports_video_generation', wasmExports['sd_ctx_supports_video_generation'], 1);
  _sd_ctx_load_control_net = Module['_sd_ctx_load_control_net'] = createExportWrapper('sd_ctx_load_control_net', wasmExports['sd_ctx_load_control_net'], 2);
  _sd_ctx_unload_control_net = Module['_sd_ctx_unload_control_net'] = createExportWrapper('sd_ctx_unload_control_net', wasmExports['sd_ctx_unload_control_net'], 1);
  _sd_ctx_has_control_net = Module['_sd_ctx_has_control_net'] = createExportWrapper('sd_ctx_has_control_net', wasmExports['sd_ctx_has_control_net'], 1);
  _sd_get_model_version_name = Module['_sd_get_model_version_name'] = createExportWrapper('sd_get_model_version_name', wasmExports['sd_get_model_version_name'], 1);
  _sd_get_default_sample_method = Module['_sd_get_default_sample_method'] = createExportWrapper('sd_get_default_sample_method', wasmExports['sd_get_default_sample_method'], 1);
  _sd_get_default_scheduler = Module['_sd_get_default_scheduler'] = createExportWrapper('sd_get_default_scheduler', wasmExports['sd_get_default_scheduler'], 2);
  _ggml_leaky_relu = Module['_ggml_leaky_relu'] = createExportWrapper('ggml_leaky_relu', wasmExports['ggml_leaky_relu'], 4);
  _generate_video = Module['_generate_video'] = createExportWrapper('generate_video', wasmExports['generate_video'], 3);
  _new_upscaler_ctx = Module['_new_upscaler_ctx'] = createExportWrapper('new_upscaler_ctx', wasmExports['new_upscaler_ctx'], 6);
  _get_upscale_factor = Module['_get_upscale_factor'] = createExportWrapper('get_upscale_factor', wasmExports['get_upscale_factor'], 1);
  _get_upscaler_model_scale = Module['_get_upscaler_model_scale'] = createExportWrapper('get_upscaler_model_scale', wasmExports['get_upscaler_model_scale'], 1);
  _free_upscaler_ctx = Module['_free_upscaler_ctx'] = createExportWrapper('free_upscaler_ctx', wasmExports['free_upscaler_ctx'], 1);
  _sd_commit = Module['_sd_commit'] = createExportWrapper('sd_commit', wasmExports['sd_commit'], 0);
  _sd_version = Module['_sd_version'] = createExportWrapper('sd_version', wasmExports['sd_version'], 0);
  _ggml_backend_device_register = Module['_ggml_backend_device_register'] = createExportWrapper('ggml_backend_device_register', wasmExports['ggml_backend_device_register'], 1);
  _ggml_backend_reg_count = Module['_ggml_backend_reg_count'] = createExportWrapper('ggml_backend_reg_count', wasmExports['ggml_backend_reg_count'], 0);
  _ggml_backend_reg_get = Module['_ggml_backend_reg_get'] = createExportWrapper('ggml_backend_reg_get', wasmExports['ggml_backend_reg_get'], 1);
  _ggml_backend_dev_by_name = Module['_ggml_backend_dev_by_name'] = createExportWrapper('ggml_backend_dev_by_name', wasmExports['ggml_backend_dev_by_name'], 1);
  _ggml_backend_load = Module['_ggml_backend_load'] = createExportWrapper('ggml_backend_load', wasmExports['ggml_backend_load'], 1);
  _ggml_backend_unload = Module['_ggml_backend_unload'] = createExportWrapper('ggml_backend_unload', wasmExports['ggml_backend_unload'], 1);
  _ggml_backend_load_all_from_path = Module['_ggml_backend_load_all_from_path'] = createExportWrapper('ggml_backend_load_all_from_path', wasmExports['ggml_backend_load_all_from_path'], 1);
  _ggml_backend_cpu_reg = Module['_ggml_backend_cpu_reg'] = createExportWrapper('ggml_backend_cpu_reg', wasmExports['ggml_backend_cpu_reg'], 0);
  _ggml_get_type_traits_cpu = Module['_ggml_get_type_traits_cpu'] = createExportWrapper('ggml_get_type_traits_cpu', wasmExports['ggml_get_type_traits_cpu'], 1);
  _ggml_numa_init = Module['_ggml_numa_init'] = createExportWrapper('ggml_numa_init', wasmExports['ggml_numa_init'], 1);
  _ggml_is_numa = Module['_ggml_is_numa'] = createExportWrapper('ggml_is_numa', wasmExports['ggml_is_numa'], 0);
  _ggml_new_i32 = Module['_ggml_new_i32'] = createExportWrapper('ggml_new_i32', wasmExports['ggml_new_i32'], 2);
  _ggml_set_i32 = Module['_ggml_set_i32'] = createExportWrapper('ggml_set_i32', wasmExports['ggml_set_i32'], 2);
  _ggml_new_f32 = Module['_ggml_new_f32'] = createExportWrapper('ggml_new_f32', wasmExports['ggml_new_f32'], 2);
  _ggml_get_no_alloc = Module['_ggml_get_no_alloc'] = createExportWrapper('ggml_get_no_alloc', wasmExports['ggml_get_no_alloc'], 1);
  _ggml_nrows = Module['_ggml_nrows'] = createExportWrapper('ggml_nrows', wasmExports['ggml_nrows'], 1);
  _ggml_get_i32_1d = Module['_ggml_get_i32_1d'] = createExportWrapper('ggml_get_i32_1d', wasmExports['ggml_get_i32_1d'], 2);
  _ggml_get_i32_nd = Module['_ggml_get_i32_nd'] = createExportWrapper('ggml_get_i32_nd', wasmExports['ggml_get_i32_nd'], 5);
  _ggml_set_i32_1d = Module['_ggml_set_i32_1d'] = createExportWrapper('ggml_set_i32_1d', wasmExports['ggml_set_i32_1d'], 3);
  _ggml_set_i32_nd = Module['_ggml_set_i32_nd'] = createExportWrapper('ggml_set_i32_nd', wasmExports['ggml_set_i32_nd'], 6);
  _ggml_get_f32_1d = Module['_ggml_get_f32_1d'] = createExportWrapper('ggml_get_f32_1d', wasmExports['ggml_get_f32_1d'], 2);
  _ggml_get_f32_nd = Module['_ggml_get_f32_nd'] = createExportWrapper('ggml_get_f32_nd', wasmExports['ggml_get_f32_nd'], 5);
  _ggml_set_f32_1d = Module['_ggml_set_f32_1d'] = createExportWrapper('ggml_set_f32_1d', wasmExports['ggml_set_f32_1d'], 3);
  _ggml_set_f32_nd = Module['_ggml_set_f32_nd'] = createExportWrapper('ggml_set_f32_nd', wasmExports['ggml_set_f32_nd'], 6);
  _ggml_threadpool_free = Module['_ggml_threadpool_free'] = createExportWrapper('ggml_threadpool_free', wasmExports['ggml_threadpool_free'], 1);
  _ggml_threadpool_pause = Module['_ggml_threadpool_pause'] = createExportWrapper('ggml_threadpool_pause', wasmExports['ggml_threadpool_pause'], 1);
  _ggml_threadpool_resume = Module['_ggml_threadpool_resume'] = createExportWrapper('ggml_threadpool_resume', wasmExports['ggml_threadpool_resume'], 1);
  _ggml_is_empty = Module['_ggml_is_empty'] = createExportWrapper('ggml_is_empty', wasmExports['ggml_is_empty'], 1);
  _ggml_threadpool_new = Module['_ggml_threadpool_new'] = createExportWrapper('ggml_threadpool_new', wasmExports['ggml_threadpool_new'], 1);
  _ggml_graph_compute = Module['_ggml_graph_compute'] = createExportWrapper('ggml_graph_compute', wasmExports['ggml_graph_compute'], 2);
  _ggml_cpu_init = Module['_ggml_cpu_init'] = createExportWrapper('ggml_cpu_init', wasmExports['ggml_cpu_init'], 0);
  _ggml_new_buffer = Module['_ggml_new_buffer'] = createExportWrapper('ggml_new_buffer', wasmExports['ggml_new_buffer'], 2);
  _ggml_cpu_fp32_to_fp32 = Module['_ggml_cpu_fp32_to_fp32'] = createExportWrapper('ggml_cpu_fp32_to_fp32', wasmExports['ggml_cpu_fp32_to_fp32'], 3);
  _ggml_cpu_fp32_to_fp16 = Module['_ggml_cpu_fp32_to_fp16'] = createExportWrapper('ggml_cpu_fp32_to_fp16', wasmExports['ggml_cpu_fp32_to_fp16'], 3);
  _ggml_cpu_fp16_to_fp32 = Module['_ggml_cpu_fp16_to_fp32'] = createExportWrapper('ggml_cpu_fp16_to_fp32', wasmExports['ggml_cpu_fp16_to_fp32'], 3);
  _ggml_cpu_fp32_to_bf16 = Module['_ggml_cpu_fp32_to_bf16'] = createExportWrapper('ggml_cpu_fp32_to_bf16', wasmExports['ggml_cpu_fp32_to_bf16'], 3);
  _ggml_cpu_fp32_to_i32 = Module['_ggml_cpu_fp32_to_i32'] = createExportWrapper('ggml_cpu_fp32_to_i32', wasmExports['ggml_cpu_fp32_to_i32'], 3);
  _ggml_cpu_bf16_to_fp32 = Module['_ggml_cpu_bf16_to_fp32'] = createExportWrapper('ggml_cpu_bf16_to_fp32', wasmExports['ggml_cpu_bf16_to_fp32'], 3);
  _ggml_cpu_has_avx = Module['_ggml_cpu_has_avx'] = createExportWrapper('ggml_cpu_has_avx', wasmExports['ggml_cpu_has_avx'], 0);
  _ggml_cpu_has_avx_vnni = Module['_ggml_cpu_has_avx_vnni'] = createExportWrapper('ggml_cpu_has_avx_vnni', wasmExports['ggml_cpu_has_avx_vnni'], 0);
  _ggml_cpu_has_avx2 = Module['_ggml_cpu_has_avx2'] = createExportWrapper('ggml_cpu_has_avx2', wasmExports['ggml_cpu_has_avx2'], 0);
  _ggml_cpu_has_avx512 = Module['_ggml_cpu_has_avx512'] = createExportWrapper('ggml_cpu_has_avx512', wasmExports['ggml_cpu_has_avx512'], 0);
  _ggml_cpu_has_avx512_vbmi = Module['_ggml_cpu_has_avx512_vbmi'] = createExportWrapper('ggml_cpu_has_avx512_vbmi', wasmExports['ggml_cpu_has_avx512_vbmi'], 0);
  _ggml_cpu_has_avx512_vnni = Module['_ggml_cpu_has_avx512_vnni'] = createExportWrapper('ggml_cpu_has_avx512_vnni', wasmExports['ggml_cpu_has_avx512_vnni'], 0);
  _ggml_cpu_has_avx512_bf16 = Module['_ggml_cpu_has_avx512_bf16'] = createExportWrapper('ggml_cpu_has_avx512_bf16', wasmExports['ggml_cpu_has_avx512_bf16'], 0);
  _ggml_cpu_has_amx_int8 = Module['_ggml_cpu_has_amx_int8'] = createExportWrapper('ggml_cpu_has_amx_int8', wasmExports['ggml_cpu_has_amx_int8'], 0);
  _ggml_cpu_has_bmi2 = Module['_ggml_cpu_has_bmi2'] = createExportWrapper('ggml_cpu_has_bmi2', wasmExports['ggml_cpu_has_bmi2'], 0);
  _ggml_cpu_has_fma = Module['_ggml_cpu_has_fma'] = createExportWrapper('ggml_cpu_has_fma', wasmExports['ggml_cpu_has_fma'], 0);
  _ggml_cpu_has_arm_fma = Module['_ggml_cpu_has_arm_fma'] = createExportWrapper('ggml_cpu_has_arm_fma', wasmExports['ggml_cpu_has_arm_fma'], 0);
  _ggml_cpu_has_riscv_v = Module['_ggml_cpu_has_riscv_v'] = createExportWrapper('ggml_cpu_has_riscv_v', wasmExports['ggml_cpu_has_riscv_v'], 0);
  _ggml_cpu_get_rvv_vlen = Module['_ggml_cpu_get_rvv_vlen'] = createExportWrapper('ggml_cpu_get_rvv_vlen', wasmExports['ggml_cpu_get_rvv_vlen'], 0);
  _ggml_cpu_has_f16c = Module['_ggml_cpu_has_f16c'] = createExportWrapper('ggml_cpu_has_f16c', wasmExports['ggml_cpu_has_f16c'], 0);
  _ggml_cpu_has_fp16_va = Module['_ggml_cpu_has_fp16_va'] = createExportWrapper('ggml_cpu_has_fp16_va', wasmExports['ggml_cpu_has_fp16_va'], 0);
  _ggml_cpu_has_wasm_simd = Module['_ggml_cpu_has_wasm_simd'] = createExportWrapper('ggml_cpu_has_wasm_simd', wasmExports['ggml_cpu_has_wasm_simd'], 0);
  _ggml_cpu_has_llamafile = Module['_ggml_cpu_has_llamafile'] = createExportWrapper('ggml_cpu_has_llamafile', wasmExports['ggml_cpu_has_llamafile'], 0);
  _ggml_cpu_has_sse3 = Module['_ggml_cpu_has_sse3'] = createExportWrapper('ggml_cpu_has_sse3', wasmExports['ggml_cpu_has_sse3'], 0);
  _ggml_cpu_has_ssse3 = Module['_ggml_cpu_has_ssse3'] = createExportWrapper('ggml_cpu_has_ssse3', wasmExports['ggml_cpu_has_ssse3'], 0);
  _ggml_cpu_has_vsx = Module['_ggml_cpu_has_vsx'] = createExportWrapper('ggml_cpu_has_vsx', wasmExports['ggml_cpu_has_vsx'], 0);
  _ggml_cpu_has_vxe = Module['_ggml_cpu_has_vxe'] = createExportWrapper('ggml_cpu_has_vxe', wasmExports['ggml_cpu_has_vxe'], 0);
  _ggml_cpu_has_neon = Module['_ggml_cpu_has_neon'] = createExportWrapper('ggml_cpu_has_neon', wasmExports['ggml_cpu_has_neon'], 0);
  _ggml_cpu_has_dotprod = Module['_ggml_cpu_has_dotprod'] = createExportWrapper('ggml_cpu_has_dotprod', wasmExports['ggml_cpu_has_dotprod'], 0);
  _ggml_cpu_has_sve = Module['_ggml_cpu_has_sve'] = createExportWrapper('ggml_cpu_has_sve', wasmExports['ggml_cpu_has_sve'], 0);
  _ggml_cpu_has_matmul_int8 = Module['_ggml_cpu_has_matmul_int8'] = createExportWrapper('ggml_cpu_has_matmul_int8', wasmExports['ggml_cpu_has_matmul_int8'], 0);
  _ggml_cpu_get_sve_cnt = Module['_ggml_cpu_get_sve_cnt'] = createExportWrapper('ggml_cpu_get_sve_cnt', wasmExports['ggml_cpu_get_sve_cnt'], 0);
  _ggml_cpu_has_sme = Module['_ggml_cpu_has_sme'] = createExportWrapper('ggml_cpu_has_sme', wasmExports['ggml_cpu_has_sme'], 0);
  _ggml_cpu_has_sme2 = Module['_ggml_cpu_has_sme2'] = createExportWrapper('ggml_cpu_has_sme2', wasmExports['ggml_cpu_has_sme2'], 0);
  _ggml_guid_matches = Module['_ggml_guid_matches'] = createExportWrapper('ggml_guid_matches', wasmExports['ggml_guid_matches'], 2);
  _ggml_backend_cpu_set_threadpool = Module['_ggml_backend_cpu_set_threadpool'] = createExportWrapper('ggml_backend_cpu_set_threadpool', wasmExports['ggml_backend_cpu_set_threadpool'], 2);
  _ggml_backend_cpu_set_abort_callback = Module['_ggml_backend_cpu_set_abort_callback'] = createExportWrapper('ggml_backend_cpu_set_abort_callback', wasmExports['ggml_backend_cpu_set_abort_callback'], 3);
  _ggml_backend_cpu_set_use_ref = Module['_ggml_backend_cpu_set_use_ref'] = createExportWrapper('ggml_backend_cpu_set_use_ref', wasmExports['ggml_backend_cpu_set_use_ref'], 2);
  _ggml_backend_cpu_buffer_type = Module['_ggml_backend_cpu_buffer_type'] = createExportWrapper('ggml_backend_cpu_buffer_type', wasmExports['ggml_backend_cpu_buffer_type'], 0);
  _ggml_can_repeat = Module['_ggml_can_repeat'] = createExportWrapper('ggml_can_repeat', wasmExports['ggml_can_repeat'], 2);
  _ggml_is_contiguous_rows = Module['_ggml_is_contiguous_rows'] = createExportWrapper('ggml_is_contiguous_rows', wasmExports['ggml_is_contiguous_rows'], 1);
  _ggml_is_scalar = Module['_ggml_is_scalar'] = createExportWrapper('ggml_is_scalar', wasmExports['ggml_is_scalar'], 1);
  _ggml_rope_yarn_corr_dims = Module['_ggml_rope_yarn_corr_dims'] = createExportWrapper('ggml_rope_yarn_corr_dims', wasmExports['ggml_rope_yarn_corr_dims'], 6);
  _ggml_is_contiguous_channels = Module['_ggml_is_contiguous_channels'] = createExportWrapper('ggml_is_contiguous_channels', wasmExports['ggml_is_contiguous_channels'], 1);
  _ggml_get_data_f32 = Module['_ggml_get_data_f32'] = createExportWrapper('ggml_get_data_f32', wasmExports['ggml_get_data_f32'], 1);
  _ggml_are_same_stride = Module['_ggml_are_same_stride'] = createExportWrapper('ggml_are_same_stride', wasmExports['ggml_are_same_stride'], 2);
  _ggml_unary_op_name = Module['_ggml_unary_op_name'] = createExportWrapper('ggml_unary_op_name', wasmExports['ggml_unary_op_name'], 1);
  _ggml_set_abort_callback = Module['_ggml_set_abort_callback'] = createExportWrapper('ggml_set_abort_callback', wasmExports['ggml_set_abort_callback'], 1);
  _ggml_fp32_to_bf16_row_ref = Module['_ggml_fp32_to_bf16_row_ref'] = createExportWrapper('ggml_fp32_to_bf16_row_ref', wasmExports['ggml_fp32_to_bf16_row_ref'], 3);
  _ggml_version = Module['_ggml_version'] = createExportWrapper('ggml_version', wasmExports['ggml_version'], 0);
  _ggml_commit = Module['_ggml_commit'] = createExportWrapper('ggml_commit', wasmExports['ggml_commit'], 0);
  _ggml_time_init = Module['_ggml_time_init'] = createExportWrapper('ggml_time_init', wasmExports['ggml_time_init'], 0);
  _ggml_cycles = Module['_ggml_cycles'] = createExportWrapper('ggml_cycles', wasmExports['ggml_cycles'], 0);
  _ggml_cycles_per_ms = Module['_ggml_cycles_per_ms'] = createExportWrapper('ggml_cycles_per_ms', wasmExports['ggml_cycles_per_ms'], 0);
  _ggml_print_object = Module['_ggml_print_object'] = createExportWrapper('ggml_print_object', wasmExports['ggml_print_object'], 1);
  _ggml_print_objects = Module['_ggml_print_objects'] = createExportWrapper('ggml_print_objects', wasmExports['ggml_print_objects'], 1);
  _ggml_nbytes_pad = Module['_ggml_nbytes_pad'] = createExportWrapper('ggml_nbytes_pad', wasmExports['ggml_nbytes_pad'], 1);
  _ggml_op_symbol = Module['_ggml_op_symbol'] = createExportWrapper('ggml_op_symbol', wasmExports['ggml_op_symbol'], 1);
  _ggml_glu_op_name = Module['_ggml_glu_op_name'] = createExportWrapper('ggml_glu_op_name', wasmExports['ggml_glu_op_name'], 1);
  _ggml_op_desc = Module['_ggml_op_desc'] = createExportWrapper('ggml_op_desc', wasmExports['ggml_op_desc'], 1);
  _ggml_is_matrix = Module['_ggml_is_matrix'] = createExportWrapper('ggml_is_matrix', wasmExports['ggml_is_matrix'], 1);
  _ggml_is_3d = Module['_ggml_is_3d'] = createExportWrapper('ggml_is_3d', wasmExports['ggml_is_3d'], 1);
  _ggml_ftype_to_ggml_type = Module['_ggml_ftype_to_ggml_type'] = createExportWrapper('ggml_ftype_to_ggml_type', wasmExports['ggml_ftype_to_ggml_type'], 1);
  _ggml_is_contiguous_0 = Module['_ggml_is_contiguous_0'] = createExportWrapper('ggml_is_contiguous_0', wasmExports['ggml_is_contiguous_0'], 1);
  _ggml_is_contiguous_2 = Module['_ggml_is_contiguous_2'] = createExportWrapper('ggml_is_contiguous_2', wasmExports['ggml_is_contiguous_2'], 1);
  _ggml_is_contiguous_to_1 = Module['_ggml_is_contiguous_to_1'] = createExportWrapper('ggml_is_contiguous_to_1', wasmExports['ggml_is_contiguous_to_1'], 1);
  _ggml_is_contiguous_to_2 = Module['_ggml_is_contiguous_to_2'] = createExportWrapper('ggml_is_contiguous_to_2', wasmExports['ggml_is_contiguous_to_2'], 1);
  _ggml_is_contiguous_to_3 = Module['_ggml_is_contiguous_to_3'] = createExportWrapper('ggml_is_contiguous_to_3', wasmExports['ggml_is_contiguous_to_3'], 1);
  _ggml_is_contiguously_allocated = Module['_ggml_is_contiguously_allocated'] = createExportWrapper('ggml_is_contiguously_allocated', wasmExports['ggml_is_contiguously_allocated'], 1);
  _ggml_is_permuted = Module['_ggml_is_permuted'] = createExportWrapper('ggml_is_permuted', wasmExports['ggml_is_permuted'], 1);
  _ggml_is_view = Module['_ggml_is_view'] = createExportWrapper('ggml_is_view', wasmExports['ggml_is_view'], 1);
  _ggml_reset = Module['_ggml_reset'] = createExportWrapper('ggml_reset', wasmExports['ggml_reset'], 1);
  _ggml_used_mem = Module['_ggml_used_mem'] = createExportWrapper('ggml_used_mem', wasmExports['ggml_used_mem'], 1);
  _ggml_set_no_alloc = Module['_ggml_set_no_alloc'] = createExportWrapper('ggml_set_no_alloc', wasmExports['ggml_set_no_alloc'], 2);
  _ggml_get_mem_buffer = Module['_ggml_get_mem_buffer'] = createExportWrapper('ggml_get_mem_buffer', wasmExports['ggml_get_mem_buffer'], 1);
  _ggml_get_mem_size = Module['_ggml_get_mem_size'] = createExportWrapper('ggml_get_mem_size', wasmExports['ggml_get_mem_size'], 1);
  _ggml_get_max_tensor_size = Module['_ggml_get_max_tensor_size'] = createExportWrapper('ggml_get_max_tensor_size', wasmExports['ggml_get_max_tensor_size'], 1);
  _ggml_get_data = Module['_ggml_get_data'] = createExportWrapper('ggml_get_data', wasmExports['ggml_get_data'], 1);
  _ggml_view_tensor = Module['_ggml_view_tensor'] = createExportWrapper('ggml_view_tensor', wasmExports['ggml_view_tensor'], 2);
  _ggml_dup = Module['_ggml_dup'] = createExportWrapper('ggml_dup', wasmExports['ggml_dup'], 2);
  _ggml_dup_inplace = Module['_ggml_dup_inplace'] = createExportWrapper('ggml_dup_inplace', wasmExports['ggml_dup_inplace'], 2);
  _ggml_add_cast = Module['_ggml_add_cast'] = createExportWrapper('ggml_add_cast', wasmExports['ggml_add_cast'], 4);
  _ggml_acc = Module['_ggml_acc'] = createExportWrapper('ggml_acc', wasmExports['ggml_acc'], 7);
  _ggml_acc_inplace = Module['_ggml_acc_inplace'] = createExportWrapper('ggml_acc_inplace', wasmExports['ggml_acc_inplace'], 7);
  _ggml_sub_inplace = Module['_ggml_sub_inplace'] = createExportWrapper('ggml_sub_inplace', wasmExports['ggml_sub_inplace'], 3);
  _ggml_div_inplace = Module['_ggml_div_inplace'] = createExportWrapper('ggml_div_inplace', wasmExports['ggml_div_inplace'], 3);
  _ggml_sqr_inplace = Module['_ggml_sqr_inplace'] = createExportWrapper('ggml_sqr_inplace', wasmExports['ggml_sqr_inplace'], 2);
  _ggml_sqrt_inplace = Module['_ggml_sqrt_inplace'] = createExportWrapper('ggml_sqrt_inplace', wasmExports['ggml_sqrt_inplace'], 2);
  _ggml_log_inplace = Module['_ggml_log_inplace'] = createExportWrapper('ggml_log_inplace', wasmExports['ggml_log_inplace'], 2);
  _ggml_expm1 = Module['_ggml_expm1'] = createExportWrapper('ggml_expm1', wasmExports['ggml_expm1'], 2);
  _ggml_unary = Module['_ggml_unary'] = createExportWrapper('ggml_unary', wasmExports['ggml_unary'], 3);
  _ggml_expm1_inplace = Module['_ggml_expm1_inplace'] = createExportWrapper('ggml_expm1_inplace', wasmExports['ggml_expm1_inplace'], 2);
  _ggml_unary_inplace = Module['_ggml_unary_inplace'] = createExportWrapper('ggml_unary_inplace', wasmExports['ggml_unary_inplace'], 3);
  _ggml_softplus_inplace = Module['_ggml_softplus_inplace'] = createExportWrapper('ggml_softplus_inplace', wasmExports['ggml_softplus_inplace'], 2);
  _ggml_sin_inplace = Module['_ggml_sin_inplace'] = createExportWrapper('ggml_sin_inplace', wasmExports['ggml_sin_inplace'], 2);
  _ggml_cos_inplace = Module['_ggml_cos_inplace'] = createExportWrapper('ggml_cos_inplace', wasmExports['ggml_cos_inplace'], 2);
  _ggml_cumsum = Module['_ggml_cumsum'] = createExportWrapper('ggml_cumsum', wasmExports['ggml_cumsum'], 2);
  _ggml_count_equal = Module['_ggml_count_equal'] = createExportWrapper('ggml_count_equal', wasmExports['ggml_count_equal'], 3);
  _ggml_repeat_back = Module['_ggml_repeat_back'] = createExportWrapper('ggml_repeat_back', wasmExports['ggml_repeat_back'], 3);
  _ggml_abs = Module['_ggml_abs'] = createExportWrapper('ggml_abs', wasmExports['ggml_abs'], 2);
  _ggml_abs_inplace = Module['_ggml_abs_inplace'] = createExportWrapper('ggml_abs_inplace', wasmExports['ggml_abs_inplace'], 2);
  _ggml_sgn = Module['_ggml_sgn'] = createExportWrapper('ggml_sgn', wasmExports['ggml_sgn'], 2);
  _ggml_sgn_inplace = Module['_ggml_sgn_inplace'] = createExportWrapper('ggml_sgn_inplace', wasmExports['ggml_sgn_inplace'], 2);
  _ggml_neg_inplace = Module['_ggml_neg_inplace'] = createExportWrapper('ggml_neg_inplace', wasmExports['ggml_neg_inplace'], 2);
  _ggml_step_inplace = Module['_ggml_step_inplace'] = createExportWrapper('ggml_step_inplace', wasmExports['ggml_step_inplace'], 2);
  _ggml_elu = Module['_ggml_elu'] = createExportWrapper('ggml_elu', wasmExports['ggml_elu'], 2);
  _ggml_elu_inplace = Module['_ggml_elu_inplace'] = createExportWrapper('ggml_elu_inplace', wasmExports['ggml_elu_inplace'], 2);
  _ggml_relu = Module['_ggml_relu'] = createExportWrapper('ggml_relu', wasmExports['ggml_relu'], 2);
  _ggml_sigmoid_inplace = Module['_ggml_sigmoid_inplace'] = createExportWrapper('ggml_sigmoid_inplace', wasmExports['ggml_sigmoid_inplace'], 2);
  _ggml_xielu = Module['_ggml_xielu'] = createExportWrapper('ggml_xielu', wasmExports['ggml_xielu'], 6);
  _ggml_silu_back = Module['_ggml_silu_back'] = createExportWrapper('ggml_silu_back', wasmExports['ggml_silu_back'], 3);
  _ggml_hardswish = Module['_ggml_hardswish'] = createExportWrapper('ggml_hardswish', wasmExports['ggml_hardswish'], 2);
  _ggml_hardsigmoid = Module['_ggml_hardsigmoid'] = createExportWrapper('ggml_hardsigmoid', wasmExports['ggml_hardsigmoid'], 2);
  _ggml_exp_inplace = Module['_ggml_exp_inplace'] = createExportWrapper('ggml_exp_inplace', wasmExports['ggml_exp_inplace'], 2);
  _ggml_floor = Module['_ggml_floor'] = createExportWrapper('ggml_floor', wasmExports['ggml_floor'], 2);
  _ggml_floor_inplace = Module['_ggml_floor_inplace'] = createExportWrapper('ggml_floor_inplace', wasmExports['ggml_floor_inplace'], 2);
  _ggml_ceil = Module['_ggml_ceil'] = createExportWrapper('ggml_ceil', wasmExports['ggml_ceil'], 2);
  _ggml_ceil_inplace = Module['_ggml_ceil_inplace'] = createExportWrapper('ggml_ceil_inplace', wasmExports['ggml_ceil_inplace'], 2);
  _ggml_round = Module['_ggml_round'] = createExportWrapper('ggml_round', wasmExports['ggml_round'], 2);
  _ggml_round_inplace = Module['_ggml_round_inplace'] = createExportWrapper('ggml_round_inplace', wasmExports['ggml_round_inplace'], 2);
  _ggml_trunc = Module['_ggml_trunc'] = createExportWrapper('ggml_trunc', wasmExports['ggml_trunc'], 2);
  _ggml_trunc_inplace = Module['_ggml_trunc_inplace'] = createExportWrapper('ggml_trunc_inplace', wasmExports['ggml_trunc_inplace'], 2);
  _ggml_glu = Module['_ggml_glu'] = createExportWrapper('ggml_glu', wasmExports['ggml_glu'], 4);
  _ggml_glu_split = Module['_ggml_glu_split'] = createExportWrapper('ggml_glu_split', wasmExports['ggml_glu_split'], 4);
  _ggml_reglu = Module['_ggml_reglu'] = createExportWrapper('ggml_reglu', wasmExports['ggml_reglu'], 2);
  _ggml_reglu_swapped = Module['_ggml_reglu_swapped'] = createExportWrapper('ggml_reglu_swapped', wasmExports['ggml_reglu_swapped'], 2);
  _ggml_reglu_split = Module['_ggml_reglu_split'] = createExportWrapper('ggml_reglu_split', wasmExports['ggml_reglu_split'], 3);
  _ggml_geglu = Module['_ggml_geglu'] = createExportWrapper('ggml_geglu', wasmExports['ggml_geglu'], 2);
  _ggml_geglu_erf = Module['_ggml_geglu_erf'] = createExportWrapper('ggml_geglu_erf', wasmExports['ggml_geglu_erf'], 2);
  _ggml_geglu_erf_swapped = Module['_ggml_geglu_erf_swapped'] = createExportWrapper('ggml_geglu_erf_swapped', wasmExports['ggml_geglu_erf_swapped'], 2);
  _ggml_geglu_erf_split = Module['_ggml_geglu_erf_split'] = createExportWrapper('ggml_geglu_erf_split', wasmExports['ggml_geglu_erf_split'], 3);
  _ggml_geglu_quick = Module['_ggml_geglu_quick'] = createExportWrapper('ggml_geglu_quick', wasmExports['ggml_geglu_quick'], 2);
  _ggml_geglu_quick_swapped = Module['_ggml_geglu_quick_swapped'] = createExportWrapper('ggml_geglu_quick_swapped', wasmExports['ggml_geglu_quick_swapped'], 2);
  _ggml_geglu_quick_split = Module['_ggml_geglu_quick_split'] = createExportWrapper('ggml_geglu_quick_split', wasmExports['ggml_geglu_quick_split'], 3);
  _ggml_swiglu_clamp = Module['_ggml_swiglu_clamp'] = createExportWrapper('ggml_swiglu_clamp', wasmExports['ggml_swiglu_clamp'], 4);
  _ggml_rms_norm_back = Module['_ggml_rms_norm_back'] = createExportWrapper('ggml_rms_norm_back', wasmExports['ggml_rms_norm_back'], 4);
  _ggml_group_norm_inplace = Module['_ggml_group_norm_inplace'] = createExportWrapper('ggml_group_norm_inplace', wasmExports['ggml_group_norm_inplace'], 4);
  _ggml_l2_norm_inplace = Module['_ggml_l2_norm_inplace'] = createExportWrapper('ggml_l2_norm_inplace', wasmExports['ggml_l2_norm_inplace'], 3);
  _ggml_prec_set_src = Module['_ggml_prec_set_src'] = createExportWrapper('ggml_prec_set_src', wasmExports['ggml_prec_set_src'], 3);
  _ggml_mul_mat_set_hint = Module['_ggml_mul_mat_set_hint'] = createExportWrapper('ggml_mul_mat_set_hint', wasmExports['ggml_mul_mat_set_hint'], 2);
  _ggml_out_prod = Module['_ggml_out_prod'] = createExportWrapper('ggml_out_prod', wasmExports['ggml_out_prod'], 3);
  _ggml_scale_bias_inplace = Module['_ggml_scale_bias_inplace'] = createExportWrapper('ggml_scale_bias_inplace', wasmExports['ggml_scale_bias_inplace'], 4);
  _ggml_set = Module['_ggml_set'] = createExportWrapper('ggml_set', wasmExports['ggml_set'], 7);
  _ggml_set_1d = Module['_ggml_set_1d'] = createExportWrapper('ggml_set_1d', wasmExports['ggml_set_1d'], 4);
  _ggml_set_1d_inplace = Module['_ggml_set_1d_inplace'] = createExportWrapper('ggml_set_1d_inplace', wasmExports['ggml_set_1d_inplace'], 4);
  _ggml_set_2d = Module['_ggml_set_2d'] = createExportWrapper('ggml_set_2d', wasmExports['ggml_set_2d'], 5);
  _ggml_set_2d_inplace = Module['_ggml_set_2d_inplace'] = createExportWrapper('ggml_set_2d_inplace', wasmExports['ggml_set_2d_inplace'], 5);
  _ggml_cont_1d = Module['_ggml_cont_1d'] = createExportWrapper('ggml_cont_1d', wasmExports['ggml_cont_1d'], 3);
  _ggml_cont_4d = Module['_ggml_cont_4d'] = createExportWrapper('ggml_cont_4d', wasmExports['ggml_cont_4d'], 6);
  _ggml_cont_2d = Module['_ggml_cont_2d'] = createExportWrapper('ggml_cont_2d', wasmExports['ggml_cont_2d'], 4);
  _ggml_cont_3d = Module['_ggml_cont_3d'] = createExportWrapper('ggml_cont_3d', wasmExports['ggml_cont_3d'], 5);
  _ggml_get_rows_back = Module['_ggml_get_rows_back'] = createExportWrapper('ggml_get_rows_back', wasmExports['ggml_get_rows_back'], 4);
  _ggml_diag = Module['_ggml_diag'] = createExportWrapper('ggml_diag', wasmExports['ggml_diag'], 2);
  _ggml_diag_mask_inf_inplace = Module['_ggml_diag_mask_inf_inplace'] = createExportWrapper('ggml_diag_mask_inf_inplace', wasmExports['ggml_diag_mask_inf_inplace'], 3);
  _ggml_diag_mask_zero = Module['_ggml_diag_mask_zero'] = createExportWrapper('ggml_diag_mask_zero', wasmExports['ggml_diag_mask_zero'], 3);
  _ggml_diag_mask_zero_inplace = Module['_ggml_diag_mask_zero_inplace'] = createExportWrapper('ggml_diag_mask_zero_inplace', wasmExports['ggml_diag_mask_zero_inplace'], 3);
  _ggml_clamp_inplace = Module['_ggml_clamp_inplace'] = createExportWrapper('ggml_clamp_inplace', wasmExports['ggml_clamp_inplace'], 4);
  _ggml_soft_max_ext_back = Module['_ggml_soft_max_ext_back'] = createExportWrapper('ggml_soft_max_ext_back', wasmExports['ggml_soft_max_ext_back'], 5);
  _ggml_soft_max_ext_back_inplace = Module['_ggml_soft_max_ext_back_inplace'] = createExportWrapper('ggml_soft_max_ext_back_inplace', wasmExports['ggml_soft_max_ext_back_inplace'], 5);
  _ggml_rope = Module['_ggml_rope'] = createExportWrapper('ggml_rope', wasmExports['ggml_rope'], 5);
  _ggml_rope_multi_inplace = Module['_ggml_rope_multi_inplace'] = createExportWrapper('ggml_rope_multi_inplace', wasmExports['ggml_rope_multi_inplace'], 14);
  _ggml_rope_inplace = Module['_ggml_rope_inplace'] = createExportWrapper('ggml_rope_inplace', wasmExports['ggml_rope_inplace'], 5);
  _ggml_rope_ext_inplace = Module['_ggml_rope_ext_inplace'] = createExportWrapper('ggml_rope_ext_inplace', wasmExports['ggml_rope_ext_inplace'], 13);
  _ggml_rope_ext_back = Module['_ggml_rope_ext_back'] = createExportWrapper('ggml_rope_ext_back', wasmExports['ggml_rope_ext_back'], 13);
  _ggml_rope_multi_back = Module['_ggml_rope_multi_back'] = createExportWrapper('ggml_rope_multi_back', wasmExports['ggml_rope_multi_back'], 14);
  _ggml_rope_set_offset = Module['_ggml_rope_set_offset'] = createExportWrapper('ggml_rope_set_offset', wasmExports['ggml_rope_set_offset'], 2);
  _ggml_im2col_back = Module['_ggml_im2col_back'] = createExportWrapper('ggml_im2col_back', wasmExports['ggml_im2col_back'], 11);
  _ggml_conv_1d_ph = Module['_ggml_conv_1d_ph'] = createExportWrapper('ggml_conv_1d_ph', wasmExports['ggml_conv_1d_ph'], 5);
  _ggml_conv_1d_dw_ph = Module['_ggml_conv_1d_dw_ph'] = createExportWrapper('ggml_conv_1d_dw_ph', wasmExports['ggml_conv_1d_dw_ph'], 5);
  _ggml_col2im_1d = Module['_ggml_col2im_1d'] = createExportWrapper('ggml_col2im_1d', wasmExports['ggml_col2im_1d'], 5);
  _ggml_conv_2d_sk_p0 = Module['_ggml_conv_2d_sk_p0'] = createExportWrapper('ggml_conv_2d_sk_p0', wasmExports['ggml_conv_2d_sk_p0'], 3);
  _ggml_conv_2d_s1_ph = Module['_ggml_conv_2d_s1_ph'] = createExportWrapper('ggml_conv_2d_s1_ph', wasmExports['ggml_conv_2d_s1_ph'], 3);
  _ggml_conv_transpose_2d_p0 = Module['_ggml_conv_transpose_2d_p0'] = createExportWrapper('ggml_conv_transpose_2d_p0', wasmExports['ggml_conv_transpose_2d_p0'], 4);
  _ggml_pool_1d = Module['_ggml_pool_1d'] = createExportWrapper('ggml_pool_1d', wasmExports['ggml_pool_1d'], 6);
  _ggml_pool_2d_back = Module['_ggml_pool_2d_back'] = createExportWrapper('ggml_pool_2d_back', wasmExports['ggml_pool_2d_back'], 10);
  _ggml_pad_circular = Module['_ggml_pad_circular'] = createExportWrapper('ggml_pad_circular', wasmExports['ggml_pad_circular'], 6);
  _ggml_pad_reflect_1d = Module['_ggml_pad_reflect_1d'] = createExportWrapper('ggml_pad_reflect_1d', wasmExports['ggml_pad_reflect_1d'], 4);
  _ggml_tri = Module['_ggml_tri'] = createExportWrapper('ggml_tri', wasmExports['ggml_tri'], 3);
  _ggml_fill = Module['_ggml_fill'] = createExportWrapper('ggml_fill', wasmExports['ggml_fill'], 3);
  _ggml_fill_inplace = Module['_ggml_fill_inplace'] = createExportWrapper('ggml_fill_inplace', wasmExports['ggml_fill_inplace'], 3);
  _ggml_argsort = Module['_ggml_argsort'] = createExportWrapper('ggml_argsort', wasmExports['ggml_argsort'], 3);
  _ggml_top_k = Module['_ggml_top_k'] = createExportWrapper('ggml_top_k', wasmExports['ggml_top_k'], 3);
  _ggml_flash_attn_ext_get_prec = Module['_ggml_flash_attn_ext_get_prec'] = createExportWrapper('ggml_flash_attn_ext_get_prec', wasmExports['ggml_flash_attn_ext_get_prec'], 1);
  _ggml_flash_attn_ext_set_n_kv_max = Module['_ggml_flash_attn_ext_set_n_kv_max'] = createExportWrapper('ggml_flash_attn_ext_set_n_kv_max', wasmExports['ggml_flash_attn_ext_set_n_kv_max'], 2);
  _ggml_flash_attn_back = Module['_ggml_flash_attn_back'] = createExportWrapper('ggml_flash_attn_back', wasmExports['ggml_flash_attn_back'], 6);
  _ggml_ssm_conv = Module['_ggml_ssm_conv'] = createExportWrapper('ggml_ssm_conv', wasmExports['ggml_ssm_conv'], 3);
  _ggml_ssm_scan = Module['_ggml_ssm_scan'] = createExportWrapper('ggml_ssm_scan', wasmExports['ggml_ssm_scan'], 9);
  _ggml_win_part = Module['_ggml_win_part'] = createExportWrapper('ggml_win_part', wasmExports['ggml_win_part'], 3);
  _ggml_win_unpart = Module['_ggml_win_unpart'] = createExportWrapper('ggml_win_unpart', wasmExports['ggml_win_unpart'], 5);
  _ggml_get_rel_pos = Module['_ggml_get_rel_pos'] = createExportWrapper('ggml_get_rel_pos', wasmExports['ggml_get_rel_pos'], 4);
  _ggml_add_rel_pos = Module['_ggml_add_rel_pos'] = createExportWrapper('ggml_add_rel_pos', wasmExports['ggml_add_rel_pos'], 4);
  _ggml_add_rel_pos_inplace = Module['_ggml_add_rel_pos_inplace'] = createExportWrapper('ggml_add_rel_pos_inplace', wasmExports['ggml_add_rel_pos_inplace'], 4);
  _ggml_rwkv_wkv6 = Module['_ggml_rwkv_wkv6'] = createExportWrapper('ggml_rwkv_wkv6', wasmExports['ggml_rwkv_wkv6'], 7);
  _ggml_gated_linear_attn = Module['_ggml_gated_linear_attn'] = createExportWrapper('ggml_gated_linear_attn', wasmExports['ggml_gated_linear_attn'], 7);
  _ggml_rwkv_wkv7 = Module['_ggml_rwkv_wkv7'] = createExportWrapper('ggml_rwkv_wkv7', wasmExports['ggml_rwkv_wkv7'], 8);
  _ggml_map_custom1 = Module['_ggml_map_custom1'] = createExportWrapper('ggml_map_custom1', wasmExports['ggml_map_custom1'], 5);
  _ggml_map_custom1_inplace = Module['_ggml_map_custom1_inplace'] = createExportWrapper('ggml_map_custom1_inplace', wasmExports['ggml_map_custom1_inplace'], 5);
  _ggml_map_custom2 = Module['_ggml_map_custom2'] = createExportWrapper('ggml_map_custom2', wasmExports['ggml_map_custom2'], 6);
  _ggml_map_custom2_inplace = Module['_ggml_map_custom2_inplace'] = createExportWrapper('ggml_map_custom2_inplace', wasmExports['ggml_map_custom2_inplace'], 6);
  _ggml_map_custom3 = Module['_ggml_map_custom3'] = createExportWrapper('ggml_map_custom3', wasmExports['ggml_map_custom3'], 7);
  _ggml_map_custom3_inplace = Module['_ggml_map_custom3_inplace'] = createExportWrapper('ggml_map_custom3_inplace', wasmExports['ggml_map_custom3_inplace'], 7);
  _ggml_custom_inplace = Module['_ggml_custom_inplace'] = createExportWrapper('ggml_custom_inplace', wasmExports['ggml_custom_inplace'], 7);
  _ggml_cross_entropy_loss = Module['_ggml_cross_entropy_loss'] = createExportWrapper('ggml_cross_entropy_loss', wasmExports['ggml_cross_entropy_loss'], 3);
  _ggml_cross_entropy_loss_back = Module['_ggml_cross_entropy_loss_back'] = createExportWrapper('ggml_cross_entropy_loss_back', wasmExports['ggml_cross_entropy_loss_back'], 4);
  _ggml_opt_step_adamw = Module['_ggml_opt_step_adamw'] = createExportWrapper('ggml_opt_step_adamw', wasmExports['ggml_opt_step_adamw'], 6);
  _ggml_opt_step_sgd = Module['_ggml_opt_step_sgd'] = createExportWrapper('ggml_opt_step_sgd', wasmExports['ggml_opt_step_sgd'], 4);
  _ggml_solve_tri = Module['_ggml_solve_tri'] = createExportWrapper('ggml_solve_tri', wasmExports['ggml_solve_tri'], 6);
  _ggml_lightning_indexer = Module['_ggml_lightning_indexer'] = createExportWrapper('ggml_lightning_indexer', wasmExports['ggml_lightning_indexer'], 5);
  _ggml_dsv4_hc_comb = Module['_ggml_dsv4_hc_comb'] = createExportWrapper('ggml_dsv4_hc_comb', wasmExports['ggml_dsv4_hc_comb'], 6);
  _ggml_dsv4_hc_pre = Module['_ggml_dsv4_hc_pre'] = createExportWrapper('ggml_dsv4_hc_pre', wasmExports['ggml_dsv4_hc_pre'], 3);
  _ggml_dsv4_hc_post = Module['_ggml_dsv4_hc_post'] = createExportWrapper('ggml_dsv4_hc_post', wasmExports['ggml_dsv4_hc_post'], 5);
  _ggml_build_forward_order = Module['_ggml_build_forward_order'] = createExportWrapper('ggml_build_forward_order', wasmExports['ggml_build_forward_order'], 2);
  _ggml_build_backward_expand = Module['_ggml_build_backward_expand'] = createExportWrapper('ggml_build_backward_expand', wasmExports['ggml_build_backward_expand'], 3);
  _ggml_graph_cpy = Module['_ggml_graph_cpy'] = createExportWrapper('ggml_graph_cpy', wasmExports['ggml_graph_cpy'], 2);
  _ggml_graph_dup = Module['_ggml_graph_dup'] = createExportWrapper('ggml_graph_dup', wasmExports['ggml_graph_dup'], 3);
  _ggml_set_zero = Module['_ggml_set_zero'] = createExportWrapper('ggml_set_zero', wasmExports['ggml_set_zero'], 1);
  _ggml_backend_tensor_memset = Module['_ggml_backend_tensor_memset'] = createExportWrapper('ggml_backend_tensor_memset', wasmExports['ggml_backend_tensor_memset'], 4);
  _ggml_graph_reset = Module['_ggml_graph_reset'] = createExportWrapper('ggml_graph_reset', wasmExports['ggml_graph_reset'], 1);
  _ggml_graph_get_grad_acc = Module['_ggml_graph_get_grad_acc'] = createExportWrapper('ggml_graph_get_grad_acc', wasmExports['ggml_graph_get_grad_acc'], 2);
  _ggml_graph_size = Module['_ggml_graph_size'] = createExportWrapper('ggml_graph_size', wasmExports['ggml_graph_size'], 1);
  _ggml_graph_nodes = Module['_ggml_graph_nodes'] = createExportWrapper('ggml_graph_nodes', wasmExports['ggml_graph_nodes'], 1);
  _ggml_graph_get_tensor = Module['_ggml_graph_get_tensor'] = createExportWrapper('ggml_graph_get_tensor', wasmExports['ggml_graph_get_tensor'], 2);
  _ggml_graph_get_grad = Module['_ggml_graph_get_grad'] = createExportWrapper('ggml_graph_get_grad', wasmExports['ggml_graph_get_grad'], 2);
  _ggml_graph_print = Module['_ggml_graph_print'] = createExportWrapper('ggml_graph_print', wasmExports['ggml_graph_print'], 1);
  _ggml_graph_dump_dot = Module['_ggml_graph_dump_dot'] = createExportWrapper('ggml_graph_dump_dot', wasmExports['ggml_graph_dump_dot'], 3);
  _ggml_set_loss = Module['_ggml_set_loss'] = createExportWrapper('ggml_set_loss', wasmExports['ggml_set_loss'], 1);
  _ggml_quantize_init = Module['_ggml_quantize_init'] = createExportWrapper('ggml_quantize_init', wasmExports['ggml_quantize_init'], 1);
  _ggml_quantize_free = Module['_ggml_quantize_free'] = createExportWrapper('ggml_quantize_free', wasmExports['ggml_quantize_free'], 0);
  _ggml_quantize_requires_imatrix = Module['_ggml_quantize_requires_imatrix'] = createExportWrapper('ggml_quantize_requires_imatrix', wasmExports['ggml_quantize_requires_imatrix'], 1);
  _ggml_log_get = Module['_ggml_log_get'] = createExportWrapper('ggml_log_get', wasmExports['ggml_log_get'], 2);
  _ggml_threadpool_params_init = Module['_ggml_threadpool_params_init'] = createExportWrapper('ggml_threadpool_params_init', wasmExports['ggml_threadpool_params_init'], 2);
  _ggml_threadpool_params_match = Module['_ggml_threadpool_params_match'] = createExportWrapper('ggml_threadpool_params_match', wasmExports['ggml_threadpool_params_match'], 2);
  _ggml_tallocr_alloc = Module['_ggml_tallocr_alloc'] = createExportWrapper('ggml_tallocr_alloc', wasmExports['ggml_tallocr_alloc'], 2);
  _ggml_gallocr_new_n = Module['_ggml_gallocr_new_n'] = createExportWrapper('ggml_gallocr_new_n', wasmExports['ggml_gallocr_new_n'], 2);
  _ggml_gallocr_reserve_n = Module['_ggml_gallocr_reserve_n'] = createExportWrapper('ggml_gallocr_reserve_n', wasmExports['ggml_gallocr_reserve_n'], 4);
  _ggml_gallocr_reserve = Module['_ggml_gallocr_reserve'] = createExportWrapper('ggml_gallocr_reserve', wasmExports['ggml_gallocr_reserve'], 2);
  _ggml_backend_buffer_reset = Module['_ggml_backend_buffer_reset'] = createExportWrapper('ggml_backend_buffer_reset', wasmExports['ggml_backend_buffer_reset'], 1);
  _ggml_backend_view_init = Module['_ggml_backend_view_init'] = createExportWrapper('ggml_backend_view_init', wasmExports['ggml_backend_view_init'], 1);
  _ggml_gallocr_get_buffer_size = Module['_ggml_gallocr_get_buffer_size'] = createExportWrapper('ggml_gallocr_get_buffer_size', wasmExports['ggml_gallocr_get_buffer_size'], 2);
  _ggml_backend_alloc_ctx_tensors_from_buft_size = Module['_ggml_backend_alloc_ctx_tensors_from_buft_size'] = createExportWrapper('ggml_backend_alloc_ctx_tensors_from_buft_size', wasmExports['ggml_backend_alloc_ctx_tensors_from_buft_size'], 2);
  _sd_bicore_set_buffer_callback_v1 = Module['_sd_bicore_set_buffer_callback_v1'] = createExportWrapper('sd_bicore_set_buffer_callback_v1', wasmExports['sd_bicore_set_buffer_callback_v1'], 1);
  _ggml_backend_buffer_name = Module['_ggml_backend_buffer_name'] = createExportWrapper('ggml_backend_buffer_name', wasmExports['ggml_backend_buffer_name'], 1);
  _ggml_backend_buffer_init_tensor = Module['_ggml_backend_buffer_init_tensor'] = createExportWrapper('ggml_backend_buffer_init_tensor', wasmExports['ggml_backend_buffer_init_tensor'], 2);
  _ggml_backend_buffer_clear = Module['_ggml_backend_buffer_clear'] = createExportWrapper('ggml_backend_buffer_clear', wasmExports['ggml_backend_buffer_clear'], 2);
  _ggml_backend_buffer_get_max_size = Module['_ggml_backend_buffer_get_max_size'] = createExportWrapper('ggml_backend_buffer_get_max_size', wasmExports['ggml_backend_buffer_get_max_size'], 1);
  _ggml_backend_guid = Module['_ggml_backend_guid'] = createExportWrapper('ggml_backend_guid', wasmExports['ggml_backend_guid'], 1);
  _ggml_backend_get_max_size = Module['_ggml_backend_get_max_size'] = createExportWrapper('ggml_backend_get_max_size', wasmExports['ggml_backend_get_max_size'], 1);
  _ggml_backend_tensor_set_2d_async = Module['_ggml_backend_tensor_set_2d_async'] = createExportWrapper('ggml_backend_tensor_set_2d_async', wasmExports['ggml_backend_tensor_set_2d_async'], 8);
  _ggml_backend_tensor_get_2d_async = Module['_ggml_backend_tensor_get_2d_async'] = createExportWrapper('ggml_backend_tensor_get_2d_async', wasmExports['ggml_backend_tensor_get_2d_async'], 8);
  _ggml_backend_tensor_set_2d = Module['_ggml_backend_tensor_set_2d'] = createExportWrapper('ggml_backend_tensor_set_2d', wasmExports['ggml_backend_tensor_set_2d'], 7);
  _ggml_backend_tensor_get_2d = Module['_ggml_backend_tensor_get_2d'] = createExportWrapper('ggml_backend_tensor_get_2d', wasmExports['ggml_backend_tensor_get_2d'], 7);
  _ggml_backend_graph_plan_create = Module['_ggml_backend_graph_plan_create'] = createExportWrapper('ggml_backend_graph_plan_create', wasmExports['ggml_backend_graph_plan_create'], 2);
  _ggml_backend_graph_plan_free = Module['_ggml_backend_graph_plan_free'] = createExportWrapper('ggml_backend_graph_plan_free', wasmExports['ggml_backend_graph_plan_free'], 2);
  _ggml_backend_graph_plan_compute = Module['_ggml_backend_graph_plan_compute'] = createExportWrapper('ggml_backend_graph_plan_compute', wasmExports['ggml_backend_graph_plan_compute'], 2);
  _ggml_backend_dev_supports_buft = Module['_ggml_backend_dev_supports_buft'] = createExportWrapper('ggml_backend_dev_supports_buft', wasmExports['ggml_backend_dev_supports_buft'], 2);
  _ggml_backend_offload_op = Module['_ggml_backend_offload_op'] = createExportWrapper('ggml_backend_offload_op', wasmExports['ggml_backend_offload_op'], 2);
  _ggml_backend_dev_offload_op = Module['_ggml_backend_dev_offload_op'] = createExportWrapper('ggml_backend_dev_offload_op', wasmExports['ggml_backend_dev_offload_op'], 2);
  _ggml_backend_event_wait = Module['_ggml_backend_event_wait'] = createExportWrapper('ggml_backend_event_wait', wasmExports['ggml_backend_event_wait'], 2);
  _ggml_backend_sched_split_graph = Module['_ggml_backend_sched_split_graph'] = createExportWrapper('ggml_backend_sched_split_graph', wasmExports['ggml_backend_sched_split_graph'], 2);
  _ggml_backend_sched_reserve = Module['_ggml_backend_sched_reserve'] = createExportWrapper('ggml_backend_sched_reserve', wasmExports['ggml_backend_sched_reserve'], 2);
  _ggml_backend_sched_get_n_splits = Module['_ggml_backend_sched_get_n_splits'] = createExportWrapper('ggml_backend_sched_get_n_splits', wasmExports['ggml_backend_sched_get_n_splits'], 1);
  _ggml_backend_sched_get_n_copies = Module['_ggml_backend_sched_get_n_copies'] = createExportWrapper('ggml_backend_sched_get_n_copies', wasmExports['ggml_backend_sched_get_n_copies'], 1);
  _ggml_backend_sched_get_n_backends = Module['_ggml_backend_sched_get_n_backends'] = createExportWrapper('ggml_backend_sched_get_n_backends', wasmExports['ggml_backend_sched_get_n_backends'], 1);
  _ggml_backend_sched_get_backend = Module['_ggml_backend_sched_get_backend'] = createExportWrapper('ggml_backend_sched_get_backend', wasmExports['ggml_backend_sched_get_backend'], 2);
  _ggml_backend_sched_get_buffer_type = Module['_ggml_backend_sched_get_buffer_type'] = createExportWrapper('ggml_backend_sched_get_buffer_type', wasmExports['ggml_backend_sched_get_buffer_type'], 2);
  _ggml_backend_compare_graph_backend = Module['_ggml_backend_compare_graph_backend'] = createExportWrapper('ggml_backend_compare_graph_backend', wasmExports['ggml_backend_compare_graph_backend'], 7);
  _ggml_backend_meta_split_axis_name = Module['_ggml_backend_meta_split_axis_name'] = createExportWrapper('ggml_backend_meta_split_axis_name', wasmExports['ggml_backend_meta_split_axis_name'], 1);
  _ggml_backend_meta_device = Module['_ggml_backend_meta_device'] = createExportWrapper('ggml_backend_meta_device', wasmExports['ggml_backend_meta_device'], 4);
  _ggml_validate_row_data = Module['_ggml_validate_row_data'] = createExportWrapper('ggml_validate_row_data', wasmExports['ggml_validate_row_data'], 3);
  _gguf_find_key = Module['_gguf_find_key'] = createExportWrapper('gguf_find_key', wasmExports['gguf_find_key'], 2);
  _gguf_get_kv_type = Module['_gguf_get_kv_type'] = createExportWrapper('gguf_get_kv_type', wasmExports['gguf_get_kv_type'], 2);
  _gguf_type_name = Module['_gguf_type_name'] = createExportWrapper('gguf_type_name', wasmExports['gguf_type_name'], 1);
  _gguf_get_val_u32 = Module['_gguf_get_val_u32'] = createExportWrapper('gguf_get_val_u32', wasmExports['gguf_get_val_u32'], 2);
  _strerror = createExportWrapper('strerror', wasmExports['strerror'], 1);
  _gguf_get_version = Module['_gguf_get_version'] = createExportWrapper('gguf_get_version', wasmExports['gguf_get_version'], 1);
  _gguf_get_alignment = Module['_gguf_get_alignment'] = createExportWrapper('gguf_get_alignment', wasmExports['gguf_get_alignment'], 1);
  _gguf_get_data_offset = Module['_gguf_get_data_offset'] = createExportWrapper('gguf_get_data_offset', wasmExports['gguf_get_data_offset'], 1);
  _gguf_get_n_kv = Module['_gguf_get_n_kv'] = createExportWrapper('gguf_get_n_kv', wasmExports['gguf_get_n_kv'], 1);
  _gguf_get_key = Module['_gguf_get_key'] = createExportWrapper('gguf_get_key', wasmExports['gguf_get_key'], 2);
  _gguf_get_arr_type = Module['_gguf_get_arr_type'] = createExportWrapper('gguf_get_arr_type', wasmExports['gguf_get_arr_type'], 2);
  _gguf_get_arr_data = Module['_gguf_get_arr_data'] = createExportWrapper('gguf_get_arr_data', wasmExports['gguf_get_arr_data'], 2);
  _gguf_get_arr_str = Module['_gguf_get_arr_str'] = createExportWrapper('gguf_get_arr_str', wasmExports['gguf_get_arr_str'], 3);
  _gguf_get_arr_n = Module['_gguf_get_arr_n'] = createExportWrapper('gguf_get_arr_n', wasmExports['gguf_get_arr_n'], 2);
  _gguf_get_val_u8 = Module['_gguf_get_val_u8'] = createExportWrapper('gguf_get_val_u8', wasmExports['gguf_get_val_u8'], 2);
  _gguf_get_val_i8 = Module['_gguf_get_val_i8'] = createExportWrapper('gguf_get_val_i8', wasmExports['gguf_get_val_i8'], 2);
  _gguf_get_val_u16 = Module['_gguf_get_val_u16'] = createExportWrapper('gguf_get_val_u16', wasmExports['gguf_get_val_u16'], 2);
  _gguf_get_val_i16 = Module['_gguf_get_val_i16'] = createExportWrapper('gguf_get_val_i16', wasmExports['gguf_get_val_i16'], 2);
  _gguf_get_val_i32 = Module['_gguf_get_val_i32'] = createExportWrapper('gguf_get_val_i32', wasmExports['gguf_get_val_i32'], 2);
  _gguf_get_val_f32 = Module['_gguf_get_val_f32'] = createExportWrapper('gguf_get_val_f32', wasmExports['gguf_get_val_f32'], 2);
  _gguf_get_val_u64 = Module['_gguf_get_val_u64'] = createExportWrapper('gguf_get_val_u64', wasmExports['gguf_get_val_u64'], 2);
  _gguf_get_val_i64 = Module['_gguf_get_val_i64'] = createExportWrapper('gguf_get_val_i64', wasmExports['gguf_get_val_i64'], 2);
  _gguf_get_val_f64 = Module['_gguf_get_val_f64'] = createExportWrapper('gguf_get_val_f64', wasmExports['gguf_get_val_f64'], 2);
  _gguf_get_val_bool = Module['_gguf_get_val_bool'] = createExportWrapper('gguf_get_val_bool', wasmExports['gguf_get_val_bool'], 2);
  _gguf_get_val_str = Module['_gguf_get_val_str'] = createExportWrapper('gguf_get_val_str', wasmExports['gguf_get_val_str'], 2);
  _gguf_get_val_data = Module['_gguf_get_val_data'] = createExportWrapper('gguf_get_val_data', wasmExports['gguf_get_val_data'], 2);
  _gguf_get_n_tensors = Module['_gguf_get_n_tensors'] = createExportWrapper('gguf_get_n_tensors', wasmExports['gguf_get_n_tensors'], 1);
  _gguf_find_tensor = Module['_gguf_find_tensor'] = createExportWrapper('gguf_find_tensor', wasmExports['gguf_find_tensor'], 2);
  _gguf_get_tensor_name = Module['_gguf_get_tensor_name'] = createExportWrapper('gguf_get_tensor_name', wasmExports['gguf_get_tensor_name'], 2);
  _gguf_get_tensor_ne = Module['_gguf_get_tensor_ne'] = createExportWrapper('gguf_get_tensor_ne', wasmExports['gguf_get_tensor_ne'], 2);
  _gguf_get_tensor_type = Module['_gguf_get_tensor_type'] = createExportWrapper('gguf_get_tensor_type', wasmExports['gguf_get_tensor_type'], 2);
  _gguf_get_tensor_size = Module['_gguf_get_tensor_size'] = createExportWrapper('gguf_get_tensor_size', wasmExports['gguf_get_tensor_size'], 2);
  _gguf_remove_key = Module['_gguf_remove_key'] = createExportWrapper('gguf_remove_key', wasmExports['gguf_remove_key'], 2);
  _gguf_set_val_u8 = Module['_gguf_set_val_u8'] = createExportWrapper('gguf_set_val_u8', wasmExports['gguf_set_val_u8'], 3);
  _gguf_set_val_i8 = Module['_gguf_set_val_i8'] = createExportWrapper('gguf_set_val_i8', wasmExports['gguf_set_val_i8'], 3);
  _gguf_set_val_u16 = Module['_gguf_set_val_u16'] = createExportWrapper('gguf_set_val_u16', wasmExports['gguf_set_val_u16'], 3);
  _gguf_set_val_i16 = Module['_gguf_set_val_i16'] = createExportWrapper('gguf_set_val_i16', wasmExports['gguf_set_val_i16'], 3);
  _gguf_set_val_u32 = Module['_gguf_set_val_u32'] = createExportWrapper('gguf_set_val_u32', wasmExports['gguf_set_val_u32'], 3);
  _gguf_set_val_i32 = Module['_gguf_set_val_i32'] = createExportWrapper('gguf_set_val_i32', wasmExports['gguf_set_val_i32'], 3);
  _gguf_set_val_f32 = Module['_gguf_set_val_f32'] = createExportWrapper('gguf_set_val_f32', wasmExports['gguf_set_val_f32'], 3);
  _gguf_set_val_u64 = Module['_gguf_set_val_u64'] = createExportWrapper('gguf_set_val_u64', wasmExports['gguf_set_val_u64'], 3);
  _gguf_set_val_i64 = Module['_gguf_set_val_i64'] = createExportWrapper('gguf_set_val_i64', wasmExports['gguf_set_val_i64'], 3);
  _gguf_set_val_f64 = Module['_gguf_set_val_f64'] = createExportWrapper('gguf_set_val_f64', wasmExports['gguf_set_val_f64'], 3);
  _gguf_set_val_bool = Module['_gguf_set_val_bool'] = createExportWrapper('gguf_set_val_bool', wasmExports['gguf_set_val_bool'], 3);
  _gguf_set_val_str = Module['_gguf_set_val_str'] = createExportWrapper('gguf_set_val_str', wasmExports['gguf_set_val_str'], 3);
  _gguf_set_arr_data = Module['_gguf_set_arr_data'] = createExportWrapper('gguf_set_arr_data', wasmExports['gguf_set_arr_data'], 5);
  _gguf_set_arr_str = Module['_gguf_set_arr_str'] = createExportWrapper('gguf_set_arr_str', wasmExports['gguf_set_arr_str'], 4);
  _gguf_set_kv = Module['_gguf_set_kv'] = createExportWrapper('gguf_set_kv', wasmExports['gguf_set_kv'], 2);
  _gguf_set_tensor_type = Module['_gguf_set_tensor_type'] = createExportWrapper('gguf_set_tensor_type', wasmExports['gguf_set_tensor_type'], 3);
  _gguf_set_tensor_data = Module['_gguf_set_tensor_data'] = createExportWrapper('gguf_set_tensor_data', wasmExports['gguf_set_tensor_data'], 3);
  _gguf_get_meta_data = Module['_gguf_get_meta_data'] = createExportWrapper('gguf_get_meta_data', wasmExports['gguf_get_meta_data'], 2);
  _emwgpuCreateBindGroup = createExportWrapper('emwgpuCreateBindGroup', wasmExports['emwgpuCreateBindGroup'], 1);
  _emwgpuCreateBindGroupLayout = createExportWrapper('emwgpuCreateBindGroupLayout', wasmExports['emwgpuCreateBindGroupLayout'], 1);
  _emwgpuCreateCommandBuffer = createExportWrapper('emwgpuCreateCommandBuffer', wasmExports['emwgpuCreateCommandBuffer'], 1);
  _emwgpuCreateCommandEncoder = createExportWrapper('emwgpuCreateCommandEncoder', wasmExports['emwgpuCreateCommandEncoder'], 1);
  _emwgpuCreateComputePassEncoder = createExportWrapper('emwgpuCreateComputePassEncoder', wasmExports['emwgpuCreateComputePassEncoder'], 1);
  _emwgpuCreateComputePipeline = createExportWrapper('emwgpuCreateComputePipeline', wasmExports['emwgpuCreateComputePipeline'], 1);
  _emwgpuCreateExternalTexture = createExportWrapper('emwgpuCreateExternalTexture', wasmExports['emwgpuCreateExternalTexture'], 1);
  _emwgpuCreatePipelineLayout = createExportWrapper('emwgpuCreatePipelineLayout', wasmExports['emwgpuCreatePipelineLayout'], 1);
  _emwgpuCreateQuerySet = createExportWrapper('emwgpuCreateQuerySet', wasmExports['emwgpuCreateQuerySet'], 1);
  _emwgpuCreateRenderBundle = createExportWrapper('emwgpuCreateRenderBundle', wasmExports['emwgpuCreateRenderBundle'], 1);
  _emwgpuCreateRenderBundleEncoder = createExportWrapper('emwgpuCreateRenderBundleEncoder', wasmExports['emwgpuCreateRenderBundleEncoder'], 1);
  _emwgpuCreateRenderPassEncoder = createExportWrapper('emwgpuCreateRenderPassEncoder', wasmExports['emwgpuCreateRenderPassEncoder'], 1);
  _emwgpuCreateRenderPipeline = createExportWrapper('emwgpuCreateRenderPipeline', wasmExports['emwgpuCreateRenderPipeline'], 1);
  _emwgpuCreateSampler = createExportWrapper('emwgpuCreateSampler', wasmExports['emwgpuCreateSampler'], 1);
  _emwgpuCreateSurface = createExportWrapper('emwgpuCreateSurface', wasmExports['emwgpuCreateSurface'], 1);
  _emwgpuCreateTexture = createExportWrapper('emwgpuCreateTexture', wasmExports['emwgpuCreateTexture'], 1);
  _emwgpuCreateTextureView = createExportWrapper('emwgpuCreateTextureView', wasmExports['emwgpuCreateTextureView'], 1);
  _emwgpuCreateAdapter = createExportWrapper('emwgpuCreateAdapter', wasmExports['emwgpuCreateAdapter'], 1);
  _emwgpuImportBuffer = createExportWrapper('emwgpuImportBuffer', wasmExports['emwgpuImportBuffer'], 1);
  _emwgpuCreateDevice = createExportWrapper('emwgpuCreateDevice', wasmExports['emwgpuCreateDevice'], 2);
  _emwgpuCreateQueue = createExportWrapper('emwgpuCreateQueue', wasmExports['emwgpuCreateQueue'], 1);
  _emwgpuCreateShaderModule = createExportWrapper('emwgpuCreateShaderModule', wasmExports['emwgpuCreateShaderModule'], 1);
  _emwgpuOnCompilationInfoCompleted = createExportWrapper('emwgpuOnCompilationInfoCompleted', wasmExports['emwgpuOnCompilationInfoCompleted'], 3);
  _emwgpuOnCreateComputePipelineCompleted = createExportWrapper('emwgpuOnCreateComputePipelineCompleted', wasmExports['emwgpuOnCreateComputePipelineCompleted'], 4);
  _emwgpuOnCreateRenderPipelineCompleted = createExportWrapper('emwgpuOnCreateRenderPipelineCompleted', wasmExports['emwgpuOnCreateRenderPipelineCompleted'], 4);
  _emwgpuOnDeviceLostCompleted = createExportWrapper('emwgpuOnDeviceLostCompleted', wasmExports['emwgpuOnDeviceLostCompleted'], 3);
  _emwgpuOnMapAsyncCompleted = createExportWrapper('emwgpuOnMapAsyncCompleted', wasmExports['emwgpuOnMapAsyncCompleted'], 3);
  _emwgpuOnPopErrorScopeCompleted = createExportWrapper('emwgpuOnPopErrorScopeCompleted', wasmExports['emwgpuOnPopErrorScopeCompleted'], 4);
  _emwgpuOnRequestAdapterCompleted = createExportWrapper('emwgpuOnRequestAdapterCompleted', wasmExports['emwgpuOnRequestAdapterCompleted'], 4);
  _emwgpuOnRequestDeviceCompleted = createExportWrapper('emwgpuOnRequestDeviceCompleted', wasmExports['emwgpuOnRequestDeviceCompleted'], 4);
  _emwgpuOnWorkDoneCompleted = createExportWrapper('emwgpuOnWorkDoneCompleted', wasmExports['emwgpuOnWorkDoneCompleted'], 2);
  _emwgpuOnUncapturedError = createExportWrapper('emwgpuOnUncapturedError', wasmExports['emwgpuOnUncapturedError'], 3);
  _emscripten_stack_get_end = wasmExports['emscripten_stack_get_end'];
  _emscripten_stack_get_base = wasmExports['emscripten_stack_get_base'];
  _emscripten_builtin_memalign = createExportWrapper('emscripten_builtin_memalign', wasmExports['emscripten_builtin_memalign'], 2);
  _memalign = createExportWrapper('memalign', wasmExports['memalign'], 2);
  ___trap = wasmExports['__trap'];
  _emscripten_stack_init = wasmExports['emscripten_stack_init'];
  _emscripten_stack_get_free = wasmExports['emscripten_stack_get_free'];
  __emscripten_stack_restore = wasmExports['_emscripten_stack_restore'];
  __emscripten_stack_alloc = wasmExports['_emscripten_stack_alloc'];
  _emscripten_stack_get_current = wasmExports['emscripten_stack_get_current'];
  ___cxa_decrement_exception_refcount = createExportWrapper('__cxa_decrement_exception_refcount', wasmExports['__cxa_decrement_exception_refcount'], 1);
  ___cxa_increment_exception_refcount = createExportWrapper('__cxa_increment_exception_refcount', wasmExports['__cxa_increment_exception_refcount'], 1);
  ___thrown_object_from_unwind_exception = createExportWrapper('__thrown_object_from_unwind_exception', wasmExports['__thrown_object_from_unwind_exception'], 1);
  ___get_exception_message = createExportWrapper('__get_exception_message', wasmExports['__get_exception_message'], 3);
  memory = wasmMemory = wasmExports['memory'];
  __indirect_function_table = wasmTable = wasmExports['__indirect_function_table'];
  ___cpp_exception = wasmExports['__cpp_exception'];
}

var wasmImports = {
  /** @export */
  __assert_fail: ___assert_fail,
  /** @export */
  __syscall_fcntl64: ___syscall_fcntl64,
  /** @export */
  __syscall_fstat64: ___syscall_fstat64,
  /** @export */
  __syscall_ftruncate64: ___syscall_ftruncate64,
  /** @export */
  __syscall_getcwd: ___syscall_getcwd,
  /** @export */
  __syscall_getdents64: ___syscall_getdents64,
  /** @export */
  __syscall_ioctl: ___syscall_ioctl,
  /** @export */
  __syscall_lstat64: ___syscall_lstat64,
  /** @export */
  __syscall_newfstatat: ___syscall_newfstatat,
  /** @export */
  __syscall_openat: ___syscall_openat,
  /** @export */
  __syscall_rmdir: ___syscall_rmdir,
  /** @export */
  __syscall_stat64: ___syscall_stat64,
  /** @export */
  __syscall_unlinkat: ___syscall_unlinkat,
  /** @export */
  __throw_exception_with_stack_trace: ___throw_exception_with_stack_trace,
  /** @export */
  _abort_js: __abort_js,
  /** @export */
  _localtime_js: __localtime_js,
  /** @export */
  _mktime_js: __mktime_js,
  /** @export */
  _mmap_js: __mmap_js,
  /** @export */
  _munmap_js: __munmap_js,
  /** @export */
  _tzset_js: __tzset_js,
  /** @export */
  clock_time_get: _clock_time_get,
  /** @export */
  emscripten_date_now: _emscripten_date_now,
  /** @export */
  emscripten_get_heap_max: _emscripten_get_heap_max,
  /** @export */
  emscripten_get_now: _emscripten_get_now,
  /** @export */
  emscripten_has_asyncify: _emscripten_has_asyncify,
  /** @export */
  emscripten_resize_heap: _emscripten_resize_heap,
  /** @export */
  emwgpuAdapterRequestDevice: _emwgpuAdapterRequestDevice,
  /** @export */
  emwgpuBufferDestroy: _emwgpuBufferDestroy,
  /** @export */
  emwgpuBufferGetConstMappedRange: _emwgpuBufferGetConstMappedRange,
  /** @export */
  emwgpuBufferMapAsync: _emwgpuBufferMapAsync,
  /** @export */
  emwgpuBufferUnmap: _emwgpuBufferUnmap,
  /** @export */
  emwgpuDelete: _emwgpuDelete,
  /** @export */
  emwgpuDeviceCreateBuffer: _emwgpuDeviceCreateBuffer,
  /** @export */
  emwgpuDeviceCreateShaderModule: _emwgpuDeviceCreateShaderModule,
  /** @export */
  emwgpuDeviceDestroy: _emwgpuDeviceDestroy,
  /** @export */
  emwgpuInstanceRequestAdapter: _emwgpuInstanceRequestAdapter,
  /** @export */
  emwgpuQueueOnSubmittedWorkDone: _emwgpuQueueOnSubmittedWorkDone,
  /** @export */
  emwgpuWaitAny: _emwgpuWaitAny,
  /** @export */
  environ_get: _environ_get,
  /** @export */
  environ_sizes_get: _environ_sizes_get,
  /** @export */
  exit: _exit,
  /** @export */
  fd_close: _fd_close,
  /** @export */
  fd_read: _fd_read,
  /** @export */
  fd_seek: _fd_seek,
  /** @export */
  fd_write: _fd_write,
  /** @export */
  wgpuAdapterGetInfo: _wgpuAdapterGetInfo,
  /** @export */
  wgpuAdapterGetLimits: _wgpuAdapterGetLimits,
  /** @export */
  wgpuAdapterHasFeature: _wgpuAdapterHasFeature,
  /** @export */
  wgpuBufferGetSize: _wgpuBufferGetSize,
  /** @export */
  wgpuCommandEncoderBeginComputePass: _wgpuCommandEncoderBeginComputePass,
  /** @export */
  wgpuCommandEncoderCopyBufferToBuffer: _wgpuCommandEncoderCopyBufferToBuffer,
  /** @export */
  wgpuCommandEncoderFinish: _wgpuCommandEncoderFinish,
  /** @export */
  wgpuComputePassEncoderDispatchWorkgroups: _wgpuComputePassEncoderDispatchWorkgroups,
  /** @export */
  wgpuComputePassEncoderEnd: _wgpuComputePassEncoderEnd,
  /** @export */
  wgpuComputePassEncoderSetBindGroup: _wgpuComputePassEncoderSetBindGroup,
  /** @export */
  wgpuComputePassEncoderSetPipeline: _wgpuComputePassEncoderSetPipeline,
  /** @export */
  wgpuComputePipelineGetBindGroupLayout: _wgpuComputePipelineGetBindGroupLayout,
  /** @export */
  wgpuDeviceCreateBindGroup: _wgpuDeviceCreateBindGroup,
  /** @export */
  wgpuDeviceCreateCommandEncoder: _wgpuDeviceCreateCommandEncoder,
  /** @export */
  wgpuDeviceCreateComputePipeline: _wgpuDeviceCreateComputePipeline,
  /** @export */
  wgpuInstanceHasWGSLLanguageFeature: _wgpuInstanceHasWGSLLanguageFeature,
  /** @export */
  wgpuQueueSubmit: _wgpuQueueSubmit,
  /** @export */
  wgpuQueueWriteBuffer: _wgpuQueueWriteBuffer
};


// Argument name here must shadow the `wasmExports` global so
// that it is recognised by metadce and minify-import-export-names
// passes.
function applySignatureConversions(wasmExports) {
  // First, make a copy of the incoming exports object
  wasmExports = Object.assign({}, wasmExports);
  var makeWrapper__p = (f) => (a0) => f(BigInt(a0));
  var makeWrapper_pp = (f) => (a0) => Number(f(BigInt(a0)));
  var makeWrapper_p_ = (f) => (a0) => Number(f(a0));
  var makeWrapper_p = (f) => () => Number(f());
  var makeWrapper_ppp = (f) => (a0, a1) => Number(f(BigInt(a0), BigInt(a1)));
  var makeWrapper__ppp = (f) => (a0, a1, a2) => f(BigInt(a0), BigInt(a1), BigInt(a2));

  wasmExports['fflush'] = makeWrapper__p(wasmExports['fflush']);
  wasmExports['malloc'] = makeWrapper_pp(wasmExports['malloc']);
  wasmExports['free'] = makeWrapper__p(wasmExports['free']);
  wasmExports['strerror'] = makeWrapper_p_(wasmExports['strerror']);
  wasmExports['emscripten_stack_get_end'] = makeWrapper_p(wasmExports['emscripten_stack_get_end']);
  wasmExports['emscripten_stack_get_base'] = makeWrapper_p(wasmExports['emscripten_stack_get_base']);
  wasmExports['emscripten_builtin_memalign'] = makeWrapper_ppp(wasmExports['emscripten_builtin_memalign']);
  wasmExports['memalign'] = makeWrapper_ppp(wasmExports['memalign']);
  wasmExports['emscripten_stack_get_free'] = makeWrapper_p(wasmExports['emscripten_stack_get_free']);
  wasmExports['_emscripten_stack_restore'] = makeWrapper__p(wasmExports['_emscripten_stack_restore']);
  wasmExports['_emscripten_stack_alloc'] = makeWrapper_pp(wasmExports['_emscripten_stack_alloc']);
  wasmExports['emscripten_stack_get_current'] = makeWrapper_p(wasmExports['emscripten_stack_get_current']);
  wasmExports['__cxa_decrement_exception_refcount'] = makeWrapper__p(wasmExports['__cxa_decrement_exception_refcount']);
  wasmExports['__cxa_increment_exception_refcount'] = makeWrapper__p(wasmExports['__cxa_increment_exception_refcount']);
  wasmExports['__thrown_object_from_unwind_exception'] = makeWrapper_pp(wasmExports['__thrown_object_from_unwind_exception']);
  wasmExports['__get_exception_message'] = makeWrapper__ppp(wasmExports['__get_exception_message']);
  return wasmExports;
}


// include: postamble.js
// === Auto-generated postamble setup entry stuff ===

var calledRun;

function stackCheckInit() {
  // This is normally called automatically during __wasm_call_ctors but need to
  // get these values before even running any of the ctors so we call it redundantly
  // here.
  _emscripten_stack_init();
  // TODO(sbc): Move writeStackCookie to native to to avoid this.
  writeStackCookie();
}

async function run() {
  assert(!calledRun);
  calledRun = true;

  stackCheckInit();

  preRun();

  if (runDependencies) {
    await resolveRunDependencies();
  }

  if (ABORT) return;

  initRuntime();

  assert(!Module['_main'], 'compiled without a main, but one is present. if you added it from JS, use Module["onRuntimeInitialized"]');

  postRun();
}

function checkUnflushedContent() {
  // Compiler settings do not allow exiting the runtime, so flushing
  // the streams is not possible. but in ASSERTIONS mode we check
  // if there was something to flush, and if so tell the user they
  // should request that the runtime be exitable.
  // Normally we would not even include flush() at all, but in ASSERTIONS
  // builds we do so just for this check, and here we see if there is any
  // content to flush, that is, we check if there would have been
  // something a non-ASSERTIONS build would have not seen.
  // How we flush the streams depends on whether we are in SYSCALLS_REQUIRE_FILESYSTEM=0
  // mode (which has its own special function for this; otherwise, all
  // the code is inside libc)
  var oldOut = out;
  var oldErr = err;
  var has = false;
  out = err = (x) => {
    has = true;
  }
  try { // it doesn't matter if it fails
    _fflush(0);
    // also flush in the JS FS layer
    for (var name of ['stdout', 'stderr']) {
      var info = FS.analyzePath('/dev/' + name);
      if (!info) return;
      var stream = info.object;
      var rdev = stream.rdev;
      var tty = TTY.ttys[rdev];
      if (tty?.output?.length) {
        has = true;
      }
    }
  } catch(e) {}
  out = oldOut;
  err = oldErr;
  if (has) {
    warnOnce('stdio streams had content in them that was not flushed. you should set EXIT_RUNTIME to 1 (see the Emscripten FAQ), or make sure to emit a newline when you printf etc.');
  }
}

var wasmExports;

// In modularize mode the generated code is within a factory function so we
// can use await here (since it's not top-level-await).
wasmExports = await createWasm();
await run();

// end include: postamble.js

// include: postamble_modularize.js
// In MODULARIZE mode we wrap the generated code in a factory function
// and return either the Module itself, or a promise of the module.

// Assertion for attempting to access module properties on the incoming
// moduleArg.  In the past we used this object as the prototype of the module
// and assigned properties to it, but now we return a distinct object.  This
// keeps the instance private until it is ready (i.e the promise has been
// resolved).
for (const prop of Object.keys(Module)) {
  if (!(prop in moduleArg)) {
    Object.defineProperty(moduleArg, prop, {
      configurable: true,
      get() {
        abort(`Access to module property ('${prop}') is no longer possible via the module constructor argument; Instead, use the result of the module constructor.`)
      }
    });
  }
}
// end include: postamble_modularize.js



  return Module;
}

// Export using a UMD style export, or ES6 exports if selected
export default createStableDiffusionCore;


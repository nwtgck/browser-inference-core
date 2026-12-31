// TypeScript bindings for emscripten-generated code.  Automatically generated at compile time.
declare var RuntimeExports: {
    /** @type {!Uint8Array} */
    HEAPU8: Uint8Array;
    FS: {
        root: null;
        mounts: never[];
        devices: {};
        streams: never[];
        nextInode: number;
        nameTable: null;
        currentPath: string;
        initialized: boolean;
        ignorePermissions: boolean;
        filesystems: null;
        syncFSRequests: number;
        ErrnoError: {
            new (errno: any): {
                cause?: unknown;
                name: string;
                errno: any;
                code: string | undefined;
                message: string;
                stack?: string;
            };
        };
        FSStream: {
            new (): {
                shared: {};
                get object(): any;
                set object(val: any);
                node: any;
                get isRead(): boolean;
                get isWrite(): boolean;
                get isAppend(): number;
                flags: any;
                position: any;
            };
        };
        FSNode: {
            new (parent: any, name: any, mode: any, rdev: any): {
                node_ops: {};
                stream_ops: {};
                readMode: number;
                writeMode: number;
                mounted: null;
                parent: any;
                mount: any;
                id: number;
                name: any;
                mode: any;
                rdev: any;
                atime: number;
                mtime: number;
                ctime: number;
                get read(): boolean;
                set read(val: boolean);
                get write(): boolean;
                set write(val: boolean);
                readonly isFolder: any;
                readonly isDevice: any;
                addListener(cb: any, exclusive?: boolean): {
                    listeners: any;
                    entry: {
                        cb: any;
                        exclusive: boolean;
                    };
                };
                notifyListeners(flags: any): void;
                exclTurn: any;
            };
        };
        lookupPath(path: any, opts?: {}): {
            path: string;
            node?: undefined;
        } | {
            path: string;
            node: any;
        };
        getPath(node: any): any;
        hashName(parentid: any, name: any): number;
        hashAddNode(node: any): void;
        hashRemoveNode(node: any): void;
        lookupNode(parent: any, name: any): any;
        createNode(parent: any, name: any, mode: any, rdev: any): any;
        destroyNode(node: any): void;
        isRoot(node: any): boolean;
        isMountpoint(node: any): boolean;
        isFile(mode: any): boolean;
        isDir(mode: any): boolean;
        isLink(mode: any): boolean;
        isChrdev(mode: any): boolean;
        isBlkdev(mode: any): boolean;
        isFIFO(mode: any): boolean;
        isSocket(mode: any): boolean;
        flagsToPermissionString(flag: any): string;
        nodePermissions(node: any, perms: any): 0 | 2;
        mayLookup(dir: any): any;
        mayCreate(dir: any, name: any): any;
        mayDelete(dir: any, name: any, isdir: any): any;
        mayOpen(node: any, flags: any): any;
        checkOpExists(op: any, err: any): any;
        MAX_OPEN_FDS: number;
        nextfd(): number;
        getStreamChecked(fd: any): any;
        getStream: (fd: any) => any;
        createStream(stream: any, fd?: number): any;
        closeStream(fd: any): void;
        dupStream(origStream: any, fd?: number): any;
        doSetAttr(stream: any, node: any, attr: any): void;
        chrdev_stream_ops: {
            open(stream: any): void;
            llseek(): never;
        };
        major: (dev: any) => number;
        minor: (dev: any) => number;
        makedev: (ma: any, mi: any) => number;
        registerDevice(dev: any, ops: any): void;
        getDevice: (dev: any) => any;
        getMounts(mount: any): any[];
        syncfs(populate: any, callback: any): void;
        mount(type: any, opts: any, mountpoint: any): any;
        unmount(mountpoint: any): void;
        lookup(parent: any, name: any): any;
        mknod(path: any, mode: any, dev: any): any;
        statfs(path: any): any;
        statfsStream(stream: any): any;
        statfsNode(node: any): {
            bsize: number;
            frsize: number;
            blocks: number;
            bfree: number;
            bavail: number;
            files: any;
            ffree: number;
            fsid: number;
            flags: number;
            namelen: number;
        };
        create(path: any, mode?: number): any;
        mkdir(path: any, mode?: number): any;
        mkdirTree(path: any, mode: any): void;
        mkdev(path: any, mode: any, dev: any): any;
        symlink(oldpath: any, newpath: any): any;
        link(oldpath: any, newpath: any, flags: any): any;
        rename(old_path: any, new_path: any): void;
        rmdir(path: any): void;
        readdir(path: any): any;
        unlink(path: any): void;
        readlink(path: any): any;
        stat(path: any, dontFollow: any): any;
        fstat(fd: any): any;
        lstat(path: any): any;
        doChmod(stream: any, node: any, mode: any, dontFollow: any): void;
        chmod(path: any, mode: any, dontFollow: any): void;
        lchmod(path: any, mode: any): void;
        fchmod(fd: any, mode: any): void;
        doChown(stream: any, node: any, dontFollow: any): void;
        chown(path: any, uid: any, gid: any, dontFollow: any): void;
        lchown(path: any, uid: any, gid: any): void;
        fchown(fd: any, uid: any, gid: any): void;
        doTruncate(stream: any, node: any, len: any): void;
        truncate(path: any, len: any): void;
        ftruncate(fd: any, len: any): void;
        utime(path: any, atime: any, mtime: any, dontFollow: any): void;
        open(path: any, flags: any, mode?: number): any;
        close(stream: any): void;
        isClosed(stream: any): boolean;
        llseek(stream: any, offset: any, whence: any): any;
        read(stream: any, buffer: any, offset: any, length: any, position: any): any;
        write(stream: any, buffer: any, offset: any, length: any, position: any, canOwn: any): any;
        mmap(stream: any, length: any, position: any, prot: any, flags: any): any;
        msync(stream: any, buffer: any, offset: any, length: any, mmapFlags: any): any;
        ioctl(stream: any, cmd: any, arg: any): any;
        readFile(path: any, opts?: {}): Uint8Array<any>;
        writeFile(path: any, data: any, opts?: {}): void;
        cwd: () => any;
        chdir(path: any): void;
        createDefaultDirectories(): void;
        createDefaultDevices(): void;
        createSpecialDirectories(): void;
        createStandardStreams(input: any, output: any, error: any): void;
        staticInit(): void;
        init(input: any, output: any, error: any): void;
        quit(): void;
        findObject(path: any, dontResolveLastLink: any): any;
        analyzePath(path: any, dontResolveLastLink: any): {
            isRoot: boolean;
            exists: boolean;
            error: number;
            name: null;
            path: null;
            object: null;
            parentExists: boolean;
            parentPath: null;
            parentObject: null;
        };
        createPath(parent: any, path: any, canRead: any, canWrite: any): any;
        createFile(parent: any, name: any, properties: any, canRead: any, canWrite: any): any;
        createDataFile(parent: any, name: any, data: any, canRead: any, canWrite: any, canOwn: any): void;
        createDevice(parent: any, name: any, input: any, output: any): any;
        forceLoadFile(obj: any): true | undefined;
        createLazyFile(parent: any, name: any, url: any, canRead: any, canWrite: any): any;
    };
    WORKERFS: {
        DIR_MODE: number;
        FILE_MODE: number;
        reader: null;
        mount(mount: any): any;
        createNode(parent: any, name: any, mode: any, dev: any, contents: any, mtime: any): any;
        node_ops: {
            getattr(node: any): {
                dev: number;
                ino: any;
                mode: any;
                nlink: number;
                uid: number;
                gid: number;
                rdev: number;
                size: any;
                atime: Date;
                mtime: Date;
                ctime: Date;
                blksize: number;
                blocks: number;
            };
            setattr(node: any, attr: any): void;
            lookup(parent: any, name: any): never;
            mknod(parent: any, name: any, mode: any, dev: any): never;
            rename(oldNode: any, newDir: any, newName: any): never;
            unlink(parent: any, name: any): never;
            rmdir(parent: any, name: any): never;
            readdir(node: any): string[];
            symlink(parent: any, newName: any, oldPath: any): never;
        };
        stream_ops: {
            read(stream: any, buffer: any, offset: any, length: any, position: any): any;
            write(stream: any, buffer: any, offset: any, length: any, position: any): never;
            llseek(stream: any, offset: any, whence: any): any;
        };
    };
    /** @param {string=} sig */
    addFunction: (func: any, sig?: string | undefined) => any;
    removeFunction: (index: any) => void;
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
    UTF8ToString: (ptr: number, maxBytesToRead?: number | undefined, ignoreNul?: boolean | undefined) => string;
    stringToUTF8: (str: any, outPtr: any, maxBytesToWrite: any) => any;
    lengthBytesUTF8: (str: any) => number;
    /**
     * @param {string|null=} returnType
     * @param {Array=} argTypes
     * @param {Array=} args
     * @param {Object=} opts
     */
    ccall: (ident: any, returnType?: (string | null) | undefined, argTypes?: any[] | undefined, args?: any[] | undefined, opts?: Object | undefined) => any;
    /**
     * @param {string=} returnType
     * @param {Array=} argTypes
     * @param {Object=} opts
     */
    cwrap: (ident: any, returnType?: string | undefined, argTypes?: any[] | undefined, opts?: Object | undefined) => (...args: any[]) => any;
    FS_createPath: (...args: any[]) => any;
    FS_createDataFile: (...args: any[]) => any;
    FS_preloadFile: (parent: any, name: any, url: any, canRead: any, canWrite: any, dontCreateFile: any, canOwn: any, preFinish: any) => Promise<void>;
    FS_unlink: (...args: any[]) => any;
    FS_createLazyFile: (...args: any[]) => any;
    FS_createDevice: (...args: any[]) => any;
    addRunDependency: (id: any) => void;
    removeRunDependency: (id: any) => void;
};
interface WasmModule {
  _bicore_ggml_backend_graph_copy(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _bicore_ggml_backend_graph_copy_free(_0: bigint): Promise<void>;
  _bicore_ggml_bf16_to_fp32(_0: bigint): Promise<number>;
  _bicore_ggml_fp32_to_bf16(_0: bigint, _1: number): Promise<void>;
  _bicore_ggml_graph_plan(_0: bigint, _1: bigint, _2: number, _3: bigint): Promise<void>;
  _bicore_ggml_init(_0: bigint): Promise<bigint>;
  _bicore_ggml_opt_default_params(_0: bigint, _1: bigint, _2: number): Promise<void>;
  _bicore_ggml_opt_get_constant_optimizer_params(_0: bigint, _1: bigint): Promise<void>;
  _bicore_ggml_opt_get_default_optimizer_params(_0: bigint, _1: bigint): Promise<void>;
  _bicore_ggml_opt_init(_0: bigint): Promise<bigint>;
  _bicore_ggml_tallocr_new(_0: bigint, _1: bigint): Promise<void>;
  _bicore_ggml_threadpool_params_default(_0: bigint, _1: number): Promise<void>;
  _bicore_gguf_init_from_buffer(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _bicore_gguf_init_from_callback(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint): Promise<bigint>;
  _bicore_gguf_init_from_file(_0: bigint, _1: bigint): Promise<bigint>;
  _bicore_gguf_init_from_file_ptr(_0: bigint, _1: bigint): Promise<bigint>;
  _bicore_llama_batch_ext_add_embd(_0: bigint, _1: number, _2: bigint): Promise<number>;
  _bicore_llama_batch_ext_set_embd_state(_0: bigint, _1: number, _2: bigint): Promise<number>;
  _bicore_llama_batch_ext_set_embd_token(_0: bigint, _1: number, _2: bigint): Promise<number>;
  _bicore_llama_batch_free(_0: bigint): Promise<void>;
  _bicore_llama_batch_get_one(_0: bigint, _1: bigint, _2: number): Promise<void>;
  _bicore_llama_batch_init(_0: bigint, _1: number, _2: number, _3: number): Promise<void>;
  _bicore_llama_context_default_params(_0: bigint): Promise<void>;
  _bicore_llama_decode(_0: bigint, _1: bigint): Promise<number>;
  _bicore_llama_encode(_0: bigint, _1: bigint): Promise<number>;
  _bicore_llama_init_from_model(_0: bigint, _1: bigint): Promise<bigint>;
  _bicore_llama_model_default_params(_0: bigint): Promise<void>;
  _bicore_llama_model_init_from_user(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<bigint>;
  _bicore_llama_model_load_from_file(_0: bigint, _1: bigint): Promise<bigint>;
  _bicore_llama_model_load_from_file_ptr(_0: bigint, _1: bigint): Promise<bigint>;
  _bicore_llama_model_load_from_splits(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _bicore_llama_model_quantize_default_params(_0: bigint): Promise<void>;
  _bicore_llama_opt_init(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _bicore_llama_perf_context(_0: bigint, _1: bigint): Promise<void>;
  _bicore_llama_perf_sampler(_0: bigint, _1: bigint): Promise<void>;
  _bicore_llama_sampler_chain_default_params(_0: bigint): Promise<void>;
  _bicore_llama_sampler_chain_init(_0: bigint): Promise<bigint>;
  _bicore_mtmd_audio_stream_init(_0: bigint, _1: bigint): Promise<bigint>;
  _bicore_mtmd_audio_stream_params_default(_0: bigint): Promise<void>;
  _bicore_mtmd_context_params_default(_0: bigint): Promise<void>;
  _bicore_mtmd_gen_audio_get_info(_0: bigint, _1: bigint): Promise<void>;
  _bicore_mtmd_gen_inp_default(_0: bigint, _1: bigint): Promise<void>;
  _bicore_mtmd_gen_state_init(_0: bigint, _1: bigint): Promise<bigint>;
  _bicore_mtmd_gen_state_params_default(_0: bigint): Promise<void>;
  _bicore_mtmd_get_cap_from_file(_0: bigint, _1: bigint): Promise<void>;
  _bicore_mtmd_get_video_config(_0: bigint, _1: bigint, _2: number, _3: number, _4: number, _5: number): Promise<void>;
  _bicore_mtmd_helper_bitmap_init_from_buf(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: number, _5: bigint): Promise<void>;
  _bicore_mtmd_helper_bitmap_init_from_file(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: bigint): Promise<void>;
  _bicore_mtmd_helper_gen_audio_inp_default(_0: bigint): Promise<void>;
  _bicore_mtmd_helper_get_capabilities(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _bicore_mtmd_helper_get_media_meta(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<number>;
  _bicore_mtmd_helper_init_opt_default(_0: bigint): Promise<void>;
  _bicore_mtmd_helper_video_init_params_default(_0: bigint): Promise<void>;
  _bicore_mtmd_helper_video_init(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _bicore_mtmd_helper_video_init_from_buf(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<bigint>;
  _bicore_mtmd_helper_video_get_info(_0: bigint, _1: bigint): Promise<void>;
  _bicore_mtmd_image_tokens_get_decoder_pos(_0: bigint, _1: bigint, _2: number, _3: bigint): Promise<void>;
  _bicore_mtmd_init_from_file(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _bicore_mtmd_init_from_file_with_vision_bf16_storage(_0: bigint, _1: bigint, _2: bigint, _3: number): Promise<bigint>;
  _bicore_mtmd_init_from_file_with_vision_bf16_report(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: bigint, _5: number): Promise<bigint>;
  _bicore_abi_version(): number;
  _bicore_pointer_bytes(): number;
  _bicore_schema_hash(): bigint;
  _lcb_model_graph_schema_hash(): bigint;
  _lcb_webgpu_q8_diagnostic_schema_hash(): bigint;
  _bicore_file_backed_rows_version(): number;
  _bicore_model_file_backed_shard(_0: bigint): number;
  _malloc(_0: number): number;
  _bicore_llama_get_host_memory_v1(_0: bigint, _1: bigint, _2: bigint): number;
  _llama_get_model(_0: bigint): Promise<bigint>;
  _ggml_backend_buft_is_host(_0: bigint): Promise<number>;
  _bicore_llama_get_webgpu_memory_v1(_0: bigint, _1: bigint, _2: bigint, _3: number): number;
  _ggml_backend_buft_get_device(_0: bigint): Promise<bigint>;
  _ggml_backend_dev_backend_reg(_0: bigint): Promise<bigint>;
  _ggml_backend_reg_name(_0: bigint): Promise<bigint>;
  _llama_get_memory(_0: bigint): Promise<bigint>;
  _bicore_llama_sequence_removal_v1(_0: bigint): Promise<number>;
  _llama_model_has_encoder(_0: bigint): Promise<number>;
  _llama_model_has_decoder(_0: bigint): Promise<number>;
  _llama_model_is_diffusion(_0: bigint): Promise<number>;
  _lcb_webgpu_q8_diagnostic_version(_0: bigint): number;
  _ggml_backend_get_device(_0: bigint): Promise<bigint>;
  _ggml_backend_dev_type(_0: bigint): Promise<number>;
  _ggml_backend_reg_get_proc_address(_0: bigint, _1: bigint): Promise<bigint>;
  _lcb_webgpu_q8_diagnostic_run_v1(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: number): Promise<number>;
  _lcb_model_graph_version(): number;
  _lcb_model_graph_last_error(): bigint;
  _lcb_model_graph_architecture_known(_0: bigint): number;
  _lcb_model_graph_vocab_new(_0: bigint): bigint;
  _gguf_find_key(_0: bigint, _1: bigint): Promise<bigint>;
  _gguf_get_kv_type(_0: bigint, _1: bigint): Promise<number>;
  _gguf_get_arr_type(_0: bigint, _1: bigint): Promise<number>;
  _gguf_get_arr_n(_0: bigint, _1: bigint): Promise<bigint>;
  _lcb_model_graph_vocab_get(_0: bigint): bigint;
  _lcb_model_graph_vocab_free(_0: bigint): void;
  _lcb_model_graph_sampler_workspace_new(_0: number): bigint;
  _lcb_model_graph_sampler_workspace_free(_0: bigint): void;
  _lcb_model_graph_sample(_0: bigint, _1: bigint, _2: bigint, _3: number): number;
  _llama_sampler_apply(_0: bigint, _1: bigint): Promise<void>;
  _llama_sampler_accept(_0: bigint, _1: number): Promise<void>;
  _gguf_get_val_str(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_free(_0: bigint): Promise<void>;
  _gguf_free(_0: bigint): Promise<void>;
  _llama_chat_apply_template(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: bigint, _5: number): Promise<number>;
  _llama_model_chat_template(_0: bigint, _1: bigint): Promise<bigint>;
  _llama_model_get_vocab(_0: bigint): Promise<bigint>;
  _llama_model_meta_arr_n(_0: bigint, _1: bigint): Promise<number>;
  _llama_model_meta_arr_str(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _llama_vocab_bos(_0: bigint): Promise<number>;
  _llama_vocab_eos(_0: bigint): Promise<number>;
  _llama_vocab_get_add_bos(_0: bigint): Promise<number>;
  _llama_vocab_get_add_eos(_0: bigint): Promise<number>;
  _ggml_time_us(): Promise<bigint>;
  _llama_log_set(_0: bigint, _1: bigint): Promise<void>;
  _ggml_backend_dev_count(): bigint;
  _ggml_backend_dev_get(_0: bigint): bigint;
  _ggml_backend_dev_memory(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_backend_dev_name(_0: bigint): bigint;
  _ggml_backend_dev_description(_0: bigint): Promise<bigint>;
  _llama_print_system_info(): Promise<bigint>;
  _llama_model_meta_val_str(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<number>;
  _gguf_get_val_u32(_0: bigint, _1: bigint): Promise<number>;
  _llama_max_tensor_buft_overrides(): Promise<bigint>;
  _ggml_backend_cpu_buffer_type(): Promise<bigint>;
  _llama_supports_mmap(): Promise<number>;
  _llama_load_mode_name(_0: number): Promise<bigint>;
  _ggml_backend_dev_get_props(_0: bigint, _1: bigint): Promise<void>;
  _llama_max_devices(): Promise<bigint>;
  _llama_free(_0: bigint): Promise<void>;
  _llama_model_free(_0: bigint): Promise<void>;
  _llama_adapter_lora_init(_0: bigint, _1: bigint): Promise<bigint>;
  _llama_adapter_lora_free(_0: bigint): Promise<void>;
  _llama_adapter_meta_val_str(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<number>;
  _llama_model_meta_key_str(_0: number): Promise<bigint>;
  _llama_vocab_n_tokens(_0: bigint): Promise<number>;
  _llama_vocab_is_eog(_0: bigint, _1: number): Promise<number>;
  _llama_token_to_piece(_0: bigint, _1: number, _2: bigint, _3: number, _4: number, _5: number): Promise<number>;
  _ggml_backend_dev_by_type(_0: number): Promise<bigint>;
  _ggml_threadpool_params_init(_0: bigint, _1: number): Promise<void>;
  _ggml_threadpool_params_match(_0: bigint, _1: bigint): Promise<number>;
  _llama_attach_threadpool(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _llama_sampler_reset(_0: bigint): Promise<void>;
  _llama_memory_can_shift(_0: bigint): Promise<number>;
  _llama_model_n_layer(_0: bigint): Promise<number>;
  _llama_set_adapter_cvec(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number, _5: number): Promise<number>;
  _llama_pooling_type(_0: bigint): Promise<number>;
  _llama_vocab_sep(_0: bigint): Promise<number>;
  _llama_memory_seq_pos_max(_0: bigint, _1: number): Promise<number>;
  _llama_process(_0: bigint, _1: number, _2: bigint): Promise<number>;
  _llama_model_decoder_start_token(_0: bigint): Promise<number>;
  _llama_batch_ext_free(_0: bigint): Promise<void>;
  _llama_model_n_embd_nextn(_0: bigint): Promise<number>;
  _llama_memory_clear(_0: bigint, _1: number): Promise<void>;
  _llama_synchronize(_0: bigint): Promise<void>;
  _llama_perf_context_reset(_0: bigint): Promise<void>;
  _gguf_get_n_tensors(_0: bigint): Promise<bigint>;
  _gguf_get_tensor_name(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_get_tensor(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_n_dims(_0: bigint): Promise<number>;
  _ggml_nelements(_0: bigint): Promise<bigint>;
  _llama_set_adapters_lora(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<number>;
  _llama_n_rs_seq(_0: bigint): Promise<number>;
  _llama_memory_seq_rm(_0: bigint, _1: number, _2: number, _3: number): Promise<number>;
  _llama_memory_seq_cp(_0: bigint, _1: number, _2: number, _3: number, _4: number): Promise<void>;
  _llama_memory_seq_add(_0: bigint, _1: number, _2: number, _3: number, _4: number): Promise<void>;
  _llama_tokenize(_0: bigint, _1: bigint, _2: number, _3: bigint, _4: number, _5: number, _6: number): Promise<number>;
  _llama_detokenize(_0: bigint, _1: bigint, _2: number, _3: bigint, _4: number, _5: number, _6: number): Promise<number>;
  _llama_n_ctx(_0: bigint): Promise<number>;
  _ggml_opt_dataset_init(_0: number, _1: number, _2: bigint, _3: bigint, _4: bigint, _5: bigint): Promise<bigint>;
  _ggml_opt_dataset_data(_0: bigint): Promise<bigint>;
  _ggml_opt_dataset_labels(_0: bigint): Promise<bigint>;
  _llama_batch_ext_init(_0: bigint): Promise<bigint>;
  _llama_model_rope_type(_0: bigint): Promise<number>;
  _llama_batch_ext_clear(_0: bigint): Promise<void>;
  _llama_batch_ext_add_token(_0: bigint, _1: number, _2: number): Promise<number>;
  _llama_batch_ext_set_pos(_0: bigint, _1: number, _2: bigint): Promise<number>;
  _llama_batch_ext_add_embd_row(_0: bigint, _1: number, _2: number): Promise<number>;
  _llama_batch_ext_add_seq(_0: bigint, _1: number, _2: number): Promise<number>;
  _llama_batch_ext_set_output_logits(_0: bigint, _1: number, _2: number): Promise<number>;
  _llama_batch_ext_set_embd_state_row(_0: bigint, _1: number, _2: number): Promise<number>;
  _llama_state_save_file(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<number>;
  _llama_state_seq_get_size_ext(_0: bigint, _1: number, _2: number): Promise<bigint>;
  _llama_state_seq_get_data_ext(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number): Promise<bigint>;
  _llama_state_seq_set_data_ext(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number): Promise<bigint>;
  _llama_log_get(_0: bigint, _1: bigint): Promise<void>;
  _llama_model_n_ctx_train(_0: bigint): Promise<number>;
  _ggml_backend_buft_name(_0: bigint): Promise<bigint>;
  _llama_model_n_layer_nextn(_0: bigint): Promise<number>;
  _llama_time_us(): Promise<bigint>;
  _ggml_backend_dev_buffer_type(_0: bigint): Promise<bigint>;
  _llama_vocab_get_attr(_0: bigint, _1: number): Promise<number>;
  _llama_vocab_get_text(_0: bigint, _1: number): Promise<bigint>;
  _llama_sampler_init(_0: bigint, _1: bigint): Promise<bigint>;
  _llama_sampler_init_grammar_lazy_patterns(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: bigint): Promise<bigint>;
  _llama_sampler_init_grammar(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _llama_vocab_get_suppress_tokens(_0: bigint, _1: bigint): Promise<bigint>;
  _llama_sampler_init_logit_bias(_0: number, _1: number, _2: bigint): Promise<bigint>;
  _llama_sampler_init_adaptive_p(_0: number, _1: number, _2: number): Promise<bigint>;
  _llama_sampler_init_dry(_0: bigint, _1: number, _2: number, _3: number, _4: number, _5: bigint, _6: bigint): Promise<bigint>;
  _llama_sampler_init_top_k(_0: number): Promise<bigint>;
  _llama_sampler_init_top_p(_0: number, _1: bigint): Promise<bigint>;
  _llama_sampler_init_top_n_sigma(_0: number): Promise<bigint>;
  _llama_sampler_init_min_p(_0: number, _1: bigint): Promise<bigint>;
  _llama_sampler_init_xtc(_0: number, _1: number, _2: bigint, _3: number): Promise<bigint>;
  _llama_sampler_init_typical(_0: number, _1: bigint): Promise<bigint>;
  _llama_sampler_init_temp_ext(_0: number, _1: number, _2: number): Promise<bigint>;
  _llama_sampler_init_infill(_0: bigint): Promise<bigint>;
  _llama_sampler_init_penalties(_0: number, _1: number, _2: number, _3: number, _4: number): Promise<bigint>;
  _llama_sampler_init_dist(_0: number): Promise<bigint>;
  _llama_sampler_init_greedy(): Promise<bigint>;
  _llama_sampler_init_temp(_0: number): Promise<bigint>;
  _llama_sampler_init_mirostat_v2(_0: number, _1: number, _2: number): Promise<bigint>;
  _llama_sampler_init_mirostat(_0: number, _1: number, _2: number, _3: number, _4: number): Promise<bigint>;
  _llama_sampler_name(_0: bigint): Promise<bigint>;
  _llama_sampler_get_seed(_0: bigint): Promise<number>;
  _llama_sampler_chain_add(_0: bigint, _1: bigint): Promise<void>;
  _llama_sampler_free(_0: bigint): Promise<void>;
  _llama_sampler_clone(_0: bigint): Promise<bigint>;
  _llama_sampler_copy(_0: bigint, _1: bigint): Promise<void>;
  _llama_get_sampled_token_ith(_0: bigint, _1: number): Promise<number>;
  _llama_get_sampled_probs_ith(_0: bigint, _1: number): Promise<bigint>;
  _llama_get_sampled_logits_ith(_0: bigint, _1: number): Promise<bigint>;
  _llama_get_sampled_candidates_ith(_0: bigint, _1: number): Promise<bigint>;
  _llama_get_sampled_probs_count_ith(_0: bigint, _1: number): Promise<number>;
  _llama_get_sampled_logits_count_ith(_0: bigint, _1: number): Promise<number>;
  _llama_get_logits_ith(_0: bigint, _1: number): Promise<bigint>;
  _llama_sampler_chain_n(_0: bigint): Promise<number>;
  _llama_sampler_chain_get(_0: bigint, _1: number): Promise<bigint>;
  _llama_vocab_type(_0: bigint): Promise<number>;
  _gguf_find_tensor(_0: bigint, _1: bigint): Promise<bigint>;
  _llama_model_dflash_variant(_0: bigint): Promise<number>;
  _ggml_time_ms(): Promise<bigint>;
  _llama_model_n_embd_inp(_0: bigint): Promise<number>;
  _ggml_type_name(_0: number): Promise<bigint>;
  _llama_n_seq_max(_0: bigint): Promise<number>;
  _llama_model_target_layer_ids(_0: bigint): Promise<bigint>;
  _llama_model_target_layer_ids_n(_0: bigint): Promise<number>;
  _llama_model_n_embd(_0: bigint): Promise<number>;
  _llama_set_sampler(_0: bigint, _1: number, _2: bigint): Promise<number>;
  _llama_set_embeddings_nextn(_0: bigint, _1: number, _2: number): Promise<void>;
  _llama_set_embeddings_layer_inp(_0: bigint, _1: number, _2: number): Promise<void>;
  _llama_n_ubatch(_0: bigint): Promise<number>;
  _llama_get_embeddings_nextn(_0: bigint): Promise<bigint>;
  _llama_get_embeddings_layer_inp(_0: bigint, _1: number): Promise<bigint>;
  _llama_get_embeddings_nextn_ith(_0: bigint, _1: number): Promise<bigint>;
  _llama_model_is_recurrent(_0: bigint): Promise<number>;
  _llama_model_is_hybrid(_0: bigint): Promise<number>;
  _llama_get_ctx_other(_0: bigint): Promise<bigint>;
  _llama_n_batch(_0: bigint): Promise<number>;
  _llama_set_embeddings_nextn_dev(_0: bigint, _1: number): Promise<number>;
  _llama_set_ctx_state_src(_0: bigint, _1: bigint): Promise<number>;
  _llama_set_embeddings_nextn_rows(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<number>;
  _llama_set_nextn_layer_offset(_0: bigint, _1: number): Promise<void>;
  _llama_get_embeddings_nextn_rows(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<number>;
  _llama_vocab_mask(_0: bigint): Promise<number>;
  _llama_model_n_swa(_0: bigint): Promise<number>;
  _llama_model_n_layer_swa(_0: bigint): Promise<number>;
  _llama_set_embeddings_layer_inp_dev(_0: bigint, _1: number): Promise<void>;
  _llama_supports_embd_row(_0: bigint): Promise<number>;
  _llama_set_causal_attn(_0: bigint, _1: number): Promise<void>;
  _llama_n_ctx_seq(_0: bigint): Promise<number>;
  _llama_model_dflash_selector_top_k(_0: bigint): Promise<number>;
  _mtmd_default_marker(): Promise<bigint>;
  _gguf_init_empty(): Promise<bigint>;
  _gguf_set_val_str(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _gguf_set_val_u32(_0: bigint, _1: bigint, _2: number): Promise<void>;
  _gguf_set_val_f32(_0: bigint, _1: bigint, _2: number): Promise<void>;
  _gguf_set_val_bool(_0: bigint, _1: bigint, _2: number): Promise<void>;
  _ggml_backend_sched_get_buffer_size(_0: bigint, _1: bigint): Promise<bigint>;
  _free(_0: number): void;
  _mtmd_vision_bf16_storage_version(): Promise<number>;
  _mtmd_context_vision_bf16_storage(_0: bigint): Promise<number>;
  _mtmd_vision_bf16_diagnostics_version(): Promise<number>;
  _mtmd_vision_bf16_classify_metadata(_0: number, _1: bigint, _2: bigint): Promise<number>;
  _mtmd_free(_0: bigint): Promise<void>;
  _mtmd_tokenize(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint): Promise<number>;
  _mtmd_bitmap_free(_0: bigint): Promise<void>;
  _mtmd_tokenize_from_parts(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: number): Promise<number>;
  _mtmd_encode_chunk(_0: bigint, _1: bigint): Promise<number>;
  _mtmd_get_output_embd(_0: bigint): Promise<bigint>;
  _mtmd_batch_transfer_output(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number, _5: number, _6: number): Promise<number>;
  _ggml_tensor_overhead(): Promise<bigint>;
  _ggml_new_tensor_2d(_0: bigint, _1: number, _2: bigint, _3: bigint): Promise<bigint>;
  _mtmd_input_chunk_get_n_tokens(_0: bigint): Promise<bigint>;
  _mtmd_decode_use_mrope(_0: bigint): Promise<number>;
  _mtmd_gen_audio_read_tensor(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<bigint>;
  _mtmd_gen_audio_g2p(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<number>;
  _ggml_conv_1d(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number, _5: number): Promise<bigint>;
  _ggml_reshape_2d(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<bigint>;
  _ggml_add(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_mul_mat(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_view_1d(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<bigint>;
  _ggml_element_size(_0: bigint): Promise<bigint>;
  _ggml_norm(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_mul(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_sin(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_div(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_cont(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_reshape_3d(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint): Promise<bigint>;
  _ggml_concat(_0: bigint, _1: bigint, _2: bigint, _3: number): Promise<bigint>;
  _ggml_leaky_relu(_0: bigint, _1: bigint, _2: number, _3: number): Promise<bigint>;
  _ggml_view_2d(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint): Promise<bigint>;
  _ggml_pad(_0: bigint, _1: bigint, _2: number, _3: number, _4: number, _5: number): Promise<bigint>;
  _ggml_scale(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_set_name(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_set_input(_0: bigint): Promise<void>;
  _ggml_set_output(_0: bigint): Promise<void>;
  _ggml_build_forward_expand(_0: bigint, _1: bigint): Promise<void>;
  _ggml_reshape_1d(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_get_rows(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_transpose(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_conv_transpose_1d(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number, _5: number): Promise<bigint>;
  _ggml_pad_reflect_1d(_0: bigint, _1: bigint, _2: number, _3: number): Promise<bigint>;
  _ggml_im2col(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number, _5: number, _6: number, _7: number, _8: number, _9: number, _10: number): Promise<bigint>;
  _ggml_gelu_erf(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_new_tensor_1d(_0: bigint, _1: number, _2: bigint): Promise<bigint>;
  _ggml_permute(_0: bigint, _1: bigint, _2: number, _3: number, _4: number, _5: number): Promise<bigint>;
  _ggml_cont_3d(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint): Promise<bigint>;
  _ggml_conv_2d(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number, _5: number, _6: number, _7: number, _8: number): Promise<bigint>;
  _ggml_cont_4d(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint): Promise<bigint>;
  _ggml_pool_2d(_0: bigint, _1: bigint, _2: number, _3: number, _4: number, _5: number, _6: number, _7: number, _8: number): Promise<bigint>;
  _ggml_rms_norm(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_swiglu_swapped(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_conv_1d_ph(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number): Promise<bigint>;
  _ggml_conv_1d_dw(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number, _5: number): Promise<bigint>;
  _ggml_relu(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_silu(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_rope_ext(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: number, _5: number, _6: number, _7: number, _8: number, _9: number, _10: number, _11: number, _12: number): Promise<bigint>;
  _ggml_set_rows(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<bigint>;
  _ggml_interpolate(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: number): Promise<bigint>;
  _ggml_reshape_4d(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint): Promise<bigint>;
  _ggml_view_3d(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: bigint, _7: bigint): Promise<bigint>;
  _ggml_repeat_4d(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint): Promise<bigint>;
  _ggml_cast(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_view_4d(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: bigint, _7: bigint, _8: bigint, _9: bigint): Promise<bigint>;
  _ggml_row_size(_0: number, _1: bigint): Promise<bigint>;
  _ggml_arange(_0: bigint, _1: number, _2: number, _3: number): Promise<bigint>;
  _ggml_pad_ext(_0: bigint, _1: bigint, _2: number, _3: number, _4: number, _5: number, _6: number, _7: number, _8: number, _9: number): Promise<bigint>;
  _ggml_conv_2d_direct(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number, _5: number, _6: number, _7: number, _8: number): Promise<bigint>;
  _ggml_gelu(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_conv_2d_dw_direct(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number, _5: number, _6: number, _7: number, _8: number): Promise<bigint>;
  _ggml_soft_max(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_upscale(_0: bigint, _1: bigint, _2: number, _3: number): Promise<bigint>;
  _ggml_rope_multi(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: number, _5: bigint, _6: number, _7: number, _8: number, _9: number, _10: number, _11: number, _12: number, _13: number): Promise<bigint>;
  _ggml_mean(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_sub(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_clamp(_0: bigint, _1: bigint, _2: number, _3: number): Promise<bigint>;
  _ggml_sqrt(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_sum_rows(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_conv_2d_dw(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number, _5: number, _6: number, _7: number, _8: number): Promise<bigint>;
  _ggml_cos(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_soft_max_ext(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number): Promise<bigint>;
  _ggml_cont_2d(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<bigint>;
  _ggml_sigmoid(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_ssm_conv(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _mtmd_gen_audio_voice_name(_0: bigint, _1: number): Promise<bigint>;
  _mtmd_gen_audio_get_voice(_0: bigint, _1: bigint): Promise<bigint>;
  _mtmd_gen_state_free(_0: bigint): Promise<void>;
  _ggml_backend_buffer_free(_0: bigint): Promise<void>;
  _mtmd_gen_state_reset(_0: bigint): Promise<void>;
  _ggml_backend_buffer_clear(_0: bigint, _1: number): Promise<void>;
  _mtmd_gen_state_set_ref(_0: bigint, _1: bigint): Promise<number>;
  _mtmd_gen_state_get_ref_codes(_0: bigint, _1: bigint): Promise<bigint>;
  _mtmd_gen_audio_process(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<number>;
  _mtmd_batch_init(_0: bigint): Promise<bigint>;
  _mtmd_batch_free(_0: bigint): Promise<void>;
  _mtmd_batch_clear(_0: bigint): Promise<void>;
  _mtmd_batch_add_chunk(_0: bigint, _1: bigint): Promise<number>;
  _mtmd_batch_encode(_0: bigint): Promise<number>;
  _mtmd_input_chunk_copy(_0: bigint): Promise<bigint>;
  _mtmd_batch_get_output_embd(_0: bigint, _1: bigint): Promise<bigint>;
  _mtmd_decode_use_non_causal(_0: bigint, _1: bigint): Promise<number>;
  _mtmd_support_vision(_0: bigint): Promise<number>;
  _mtmd_support_audio(_0: bigint): Promise<number>;
  _mtmd_get_audio_sample_rate(_0: bigint): Promise<number>;
  _mtmd_get_marker(_0: bigint): Promise<bigint>;
  _mtmd_bitmap_init(_0: number, _1: number, _2: bigint): Promise<bigint>;
  _mtmd_bitmap_init_from_audio(_0: bigint, _1: bigint): Promise<bigint>;
  _mtmd_bitmap_get_nx(_0: bigint): Promise<number>;
  _mtmd_bitmap_get_ny(_0: bigint): Promise<number>;
  _mtmd_bitmap_get_data(_0: bigint): Promise<bigint>;
  _mtmd_bitmap_get_n_bytes(_0: bigint): Promise<bigint>;
  _mtmd_bitmap_is_audio(_0: bigint): Promise<number>;
  _mtmd_bitmap_is_voice(_0: bigint): Promise<number>;
  _mtmd_bitmap_get_id(_0: bigint): Promise<bigint>;
  _mtmd_bitmap_set_id(_0: bigint, _1: bigint): Promise<void>;
  _mtmd_bitmap_set_mergeable(_0: bigint, _1: number): Promise<void>;
  _mtmd_bitmap_set_is_video(_0: bigint, _1: number): Promise<void>;
  _mtmd_bitmap_set_transcript(_0: bigint, _1: bigint): Promise<void>;
  _mtmd_bitmap_init_lazy(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<bigint>;
  _mtmd_input_chunks_init(): Promise<bigint>;
  _mtmd_input_chunks_size(_0: bigint): Promise<bigint>;
  _mtmd_input_chunks_get(_0: bigint, _1: bigint): Promise<bigint>;
  _mtmd_input_chunks_free(_0: bigint): Promise<void>;
  _mtmd_input_chunk_get_type(_0: bigint): Promise<number>;
  _mtmd_input_chunk_get_tokens_text(_0: bigint, _1: bigint): Promise<bigint>;
  _mtmd_input_chunk_get_tokens_image(_0: bigint): Promise<bigint>;
  _mtmd_image_tokens_get_n_tokens(_0: bigint): Promise<bigint>;
  _mtmd_input_chunk_get_n_pos(_0: bigint): Promise<number>;
  _mtmd_image_tokens_get_n_pos(_0: bigint): Promise<number>;
  _mtmd_input_chunk_get_id(_0: bigint): Promise<bigint>;
  _mtmd_input_chunk_free(_0: bigint): Promise<void>;
  _mtmd_input_chunk_get_placeholder(_0: bigint): Promise<bigint>;
  _mtmd_input_chunk_load(_0: bigint, _1: bigint): Promise<bigint>;
  _mtmd_input_chunk_save(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<number>;
  _mtmd_image_tokens_get_id(_0: bigint): Promise<bigint>;
  _mtmd_test_create_input_chunks(): Promise<bigint>;
  _mtmd_log_set(_0: bigint, _1: bigint): Promise<void>;
  _mtmd_support_audio_stream(_0: bigint): Promise<number>;
  _mtmd_audio_stream_free(_0: bigint): Promise<void>;
  _mtmd_audio_stream_push(_0: bigint, _1: bigint, _2: bigint): Promise<number>;
  _mtmd_audio_stream_flush(_0: bigint, _1: number): Promise<number>;
  _mtmd_audio_stream_step(_0: bigint, _1: number): Promise<number>;
  _mtmd_audio_stream_get_output_embd(_0: bigint): Promise<bigint>;
  _mtmd_audio_stream_is_seq_start(_0: bigint): Promise<number>;
  _mtmd_audio_stream_get_n_rows(_0: bigint): Promise<bigint>;
  _mtmd_audio_stream_get_n_rows_flushed(_0: bigint): Promise<bigint>;
  _gguf_add_tensor(_0: bigint, _1: bigint): Promise<void>;
  _gguf_get_data_offset(_0: bigint): Promise<bigint>;
  _gguf_get_tensor_offset(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_nbytes(_0: bigint): Promise<bigint>;
  _ggml_backend_tensor_set(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<void>;
  _llama_state_seq_set_data(_0: bigint, _1: bigint, _2: bigint, _3: number): Promise<bigint>;
  _llama_batch_ext_set_output_embd(_0: bigint, _1: number, _2: number): Promise<number>;
  _llama_get_embeddings_ith(_0: bigint, _1: number): Promise<bigint>;
  _ggml_prec_set_acc(_0: bigint, _1: number): Promise<number>;
  _ggml_rope_set_offset(_0: bigint, _1: number): Promise<bigint>;
  _ggml_scale_bias(_0: bigint, _1: bigint, _2: number, _3: number): Promise<bigint>;
  _ggml_repeat(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_argsort(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_sqr(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_argmax(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_new_tensor_4d(_0: bigint, _1: number, _2: bigint, _3: bigint, _4: bigint, _5: bigint): Promise<bigint>;
  _ggml_tanh(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_top_k(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_cumsum(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_step(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_sum(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_log(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_fill(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_tri(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_swiglu_split(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_col2im_1d(_0: bigint, _1: bigint, _2: number, _3: number, _4: number): Promise<bigint>;
  _ggml_build_forward_select(_0: bigint, _1: bigint, _2: number, _3: number): Promise<bigint>;
  _ggml_cpy(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_backend_tensor_get(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<void>;
  _ggml_l2_norm(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_round(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_prec_set_src(_0: bigint, _1: number, _2: number): Promise<number>;
  _ggml_elu(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_new_tensor_3d(_0: bigint, _1: number, _2: bigint, _3: bigint, _4: bigint): Promise<bigint>;
  _ggml_exp(_0: bigint, _1: bigint): Promise<bigint>;
  _llama_get_embeddings(_0: bigint): Promise<bigint>;
  _mtmd_helper_log_set(_0: bigint, _1: bigint): Promise<void>;
  _mtmd_helper_get_n_tokens(_0: bigint): Promise<bigint>;
  _mtmd_helper_get_n_pos(_0: bigint): Promise<number>;
  _mtmd_helper_image_get_decoder_pos(_0: bigint, _1: number, _2: bigint): Promise<void>;
  _mtmd_helper_decode_image_chunk(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: number, _5: number, _6: number, _7: bigint, _8: bigint, _9: bigint): Promise<number>;
  _mtmd_helper_decode_batch_chunk(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: number, _5: number, _6: number, _7: bigint, _8: bigint, _9: bigint): Promise<number>;
  _mtmd_helper_eval_chunk_single(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number, _5: number, _6: number, _7: bigint): Promise<number>;
  _mtmd_helper_eval_chunks(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number, _5: number, _6: number, _7: bigint): Promise<number>;
  _mtmd_helper_resampler_init(_0: number, _1: number): Promise<bigint>;
  _mtmd_helper_resampler_free(_0: bigint): Promise<void>;
  _mtmd_helper_resampler_process(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<bigint>;
  _mtmd_helper_video_free(_0: bigint): Promise<void>;
  _mtmd_helper_video_read_next(_0: bigint, _1: bigint, _2: bigint): Promise<number>;
  _mtmd_helper_model_can_chat(_0: bigint, _1: bigint): Promise<number>;
  _mtmd_helper_support_video(_0: bigint): Promise<number>;
  _mtmd_helper_gen_audio_init(_0: bigint, _1: bigint): Promise<bigint>;
  _mtmd_helper_gen_audio_free(_0: bigint): Promise<void>;
  _mtmd_helper_gen_audio_max_frames(_0: bigint): Promise<number>;
  _mtmd_helper_gen_audio_reset(_0: bigint): Promise<void>;
  _mtmd_helper_gen_audio_set_input(_0: bigint, _1: bigint): Promise<number>;
  _mtmd_helper_gen_audio_step_prompt(_0: bigint, _1: number): Promise<number>;
  _mtmd_helper_gen_audio_next_is_text(_0: bigint): Promise<number>;
  _mtmd_helper_gen_audio_get_logit_bias(_0: bigint, _1: bigint): Promise<bigint>;
  _mtmd_helper_audio_stream_get_logit_bias(_0: bigint, _1: bigint, _2: bigint, _3: number): Promise<number>;
  _mtmd_helper_gen_audio_step_gen(_0: bigint, _1: number, _2: bigint, _3: bigint, _4: bigint): Promise<number>;
  _mtmd_helper_gen_audio_get_output(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint): Promise<number>;
  _mtmd_helper_gen_audio_flush(_0: bigint): Promise<number>;
  _llama_n_threads(_0: bigint): Promise<number>;
  _llama_n_threads_batch(_0: bigint): Promise<number>;
  _llama_state_seq_get_size(_0: bigint, _1: number): Promise<bigint>;
  _llama_state_seq_get_data(_0: bigint, _1: bigint, _2: bigint, _3: number): Promise<bigint>;
  _llama_get_causal_attn(_0: bigint): Promise<number>;
  _gguf_get_version(_0: bigint): Promise<number>;
  _gguf_get_alignment(_0: bigint): Promise<bigint>;
  _gguf_get_n_kv(_0: bigint): Promise<bigint>;
  _gguf_get_val_bool(_0: bigint, _1: bigint): Promise<number>;
  _gguf_get_tensor_type(_0: bigint, _1: bigint): Promise<number>;
  _ggml_fp16_to_fp32(_0: number): Promise<number>;
  _gguf_get_val_i32(_0: bigint, _1: bigint): Promise<number>;
  _ggml_get_mem_size(_0: bigint): Promise<bigint>;
  _ggml_is_matrix(_0: bigint): Promise<number>;
  _ggml_get_first_tensor(_0: bigint): Promise<bigint>;
  _ggml_get_next_tensor(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_is_vector(_0: bigint): Promise<number>;
  _ggml_is_scalar(_0: bigint): Promise<number>;
  _ggml_are_same_shape(_0: bigint, _1: bigint): Promise<number>;
  _ggml_get_name(_0: bigint): Promise<bigint>;
  _ggml_backend_synchronize(_0: bigint): Promise<void>;
  _ggml_backend_alloc_ctx_tensors_from_buft(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_backend_buffer_set_usage(_0: bigint, _1: number): Promise<void>;
  _ggml_backend_free(_0: bigint): Promise<void>;
  _gguf_get_val_f32(_0: bigint, _1: bigint): Promise<number>;
  _gguf_get_arr_data(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_new_tensor(_0: bigint, _1: number, _2: number, _3: bigint): Promise<bigint>;
  _ggml_dup_tensor(_0: bigint, _1: bigint): Promise<bigint>;
  _gguf_get_tensor_size(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_is_contiguous(_0: bigint): Promise<number>;
  _ggml_backend_dev_init(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_bf16_to_fp32_row(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_backend_init_by_type(_0: number, _1: bigint): Promise<bigint>;
  _ggml_backend_name(_0: bigint): Promise<bigint>;
  _ggml_backend_get_default_buffer_type(_0: bigint): Promise<bigint>;
  _ggml_backend_sched_new(_0: bigint, _1: bigint, _2: number, _3: bigint, _4: number, _5: number): Promise<bigint>;
  _ggml_backend_sched_free(_0: bigint): Promise<void>;
  _ggml_backend_sched_set_realloc_callback(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_backend_sched_set_eval_callback(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_graph_n_nodes(_0: bigint): Promise<number>;
  _ggml_graph_node(_0: bigint, _1: number): Promise<bigint>;
  _ggml_backend_sched_reserve(_0: bigint, _1: bigint): Promise<number>;
  _ggml_backend_sched_alloc_graph(_0: bigint, _1: bigint): Promise<number>;
  _ggml_backend_buft_get_alignment(_0: bigint): Promise<bigint>;
  _ggml_backend_buft_get_max_size(_0: bigint): Promise<bigint>;
  _ggml_backend_buft_alloc_buffer(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_graph_overhead_custom(_0: bigint, _1: number): Promise<bigint>;
  _ggml_op_name(_0: number): Promise<bigint>;
  _ggml_backend_buft_get_alloc_size(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_backend_sched_get_n_splits(_0: bigint): Promise<number>;
  _ggml_backend_supports_op(_0: bigint, _1: bigint): Promise<number>;
  _ggml_backend_sched_set_tensor_backend(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_backend_buffer_get_type(_0: bigint): Promise<bigint>;
  _ggml_backend_supports_buft(_0: bigint, _1: bigint): Promise<number>;
  _ggml_graph_overhead(): Promise<bigint>;
  _ggml_new_graph(_0: bigint): Promise<bigint>;
  _ggml_backend_sched_get_n_backends(_0: bigint): Promise<number>;
  _ggml_backend_sched_get_backend(_0: bigint, _1: number): Promise<bigint>;
  _ggml_backend_sched_reset(_0: bigint): Promise<void>;
  _ggml_backend_sched_graph_compute(_0: bigint, _1: bigint): Promise<number>;
  _ggml_hardswish(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_hardsigmoid(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_backend_buffer_reset(_0: bigint): Promise<void>;
  _ggml_reset(_0: bigint): Promise<void>;
  _ggml_nrows(_0: bigint): Promise<bigint>;
  _ggml_backend_buffer_get_size(_0: bigint): Promise<bigint>;
  _ggml_tallocr_alloc(_0: bigint, _1: bigint): Promise<number>;
  _ggml_backend_view_init(_0: bigint): Promise<number>;
  _ggml_backend_tensor_copy(_0: bigint, _1: bigint): Promise<void>;
  _ggml_backend_sched_get_tensor_backend(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_graph_get_tensor(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_backend_alloc_ctx_tensors(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_softplus(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_dup(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_abs(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_pool_1d(_0: bigint, _1: bigint, _2: number, _3: number, _4: number, _5: number): Promise<bigint>;
  _ggml_roll(_0: bigint, _1: bigint, _2: number, _3: number, _4: number, _5: number): Promise<bigint>;
  _ggml_fp32_to_fp16_row(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_backend_tensor_memset(_0: bigint, _1: number, _2: bigint, _3: bigint): Promise<void>;
  _ggml_new_graph_custom(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_build_forward_order(_0: bigint, _1: bigint): Promise<void>;
  _ggml_flash_attn_ext(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: number, _6: number, _7: number): Promise<bigint>;
  _ggml_flash_attn_ext_set_sinks(_0: bigint, _1: bigint): Promise<void>;
  _ggml_soft_max_add_sinks(_0: bigint, _1: bigint): Promise<void>;
  _ggml_mul_mat_id(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<bigint>;
  _ggml_swiglu_clamp(_0: bigint, _1: bigint, _2: bigint, _3: number): Promise<bigint>;
  _ggml_geglu_split(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_geglu_erf_split(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_geglu_quick_split(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_gelu_quick(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_get_compute_type(_0: bigint): Promise<number>;
  _ggml_set_compute_type(_0: bigint, _1: number): Promise<void>;
  _ggml_mul_mat_set_hint(_0: bigint, _1: number): Promise<void>;
  _ggml_set_type(_0: bigint, _1: number): Promise<void>;
  _ggml_dsv4_hc_pre_gated(_0: bigint, _1: bigint, _2: bigint, _3: number): Promise<bigint>;
  _ggml_dsv4_hc_post(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint): Promise<bigint>;
  _ggml_sgn(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_backend_dev_supports_op(_0: bigint, _1: bigint): number;
  _llama_model_bicore_arch_optimizations(_0: bigint): number;
  _ggml_type_size(_0: number): Promise<bigint>;
  _ggml_backend_reg_by_name(_0: bigint): Promise<bigint>;
  _ggml_backend_dev_supports_buft(_0: bigint, _1: bigint): Promise<number>;
  _ggml_lightning_indexer(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint): Promise<bigint>;
  _ggml_backend_sched_get_buffer_type(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_top_k_mask(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint): Promise<bigint>;
  _ggml_custom_4d(_0: bigint, _1: number, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: bigint, _7: number, _8: bigint, _9: number, _10: bigint): Promise<bigint>;
  _ggml_neg(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_dsv4_hc_pre(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_diag(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_gated_linear_attn(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: number): Promise<bigint>;
  _ggml_rwkv_wkv6(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: bigint): Promise<bigint>;
  _ggml_get_type_traits(_0: number): Promise<bigint>;
  _ggml_backend_buffer_is_host(_0: bigint): number;
  _ggml_fp32_to_fp16(_0: number): Promise<number>;
  _ggml_dsv4_hc_comb(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: number, _5: number): Promise<bigint>;
  _ggml_rope_ext_back(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: number, _5: number, _6: number, _7: number, _8: number, _9: number, _10: number, _11: number, _12: number): Promise<bigint>;
  _ggml_is_quantized(_0: number): Promise<number>;
  _ggml_gated_delta_net_ext(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: bigint, _7: bigint, _8: bigint, _9: bigint, _10: bigint, _11: number): Promise<bigint>;
  _ggml_out_prod(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_ssm_scan(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: bigint, _7: bigint, _8: bigint): Promise<bigint>;
  _ggml_cont_1d(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _llama_flash_attn_type_name(_0: number): Promise<bigint>;
  _llama_load_mode_from_str(_0: bigint): Promise<number>;
  _llama_supports_mlock(): Promise<number>;
  _llama_supports_gpu_offload(): Promise<number>;
  _ggml_backend_reg_count(): Promise<bigint>;
  _ggml_backend_load_all(): Promise<void>;
  _llama_supports_rpc(): Promise<number>;
  _llama_version(): Promise<bigint>;
  _llama_backend_init(): Promise<void>;
  _ggml_time_init(): Promise<void>;
  _llama_numa_init(_0: number): Promise<void>;
  _llama_backend_free(): Promise<void>;
  _ggml_quantize_free(): Promise<void>;
  _llama_model_load_with_output_limit(_0: bigint, _1: bigint, _2: bigint, _3: number): Promise<bigint>;
  _llama_model_get_output_column_placement(_0: bigint, _1: bigint): number;
  _llama_model_load_without_optional_expert_storage(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _llama_model_save_to_file(_0: bigint, _1: bigint): Promise<void>;
  _llama_split_path(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number): Promise<number>;
  _llama_split_prefix(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number): Promise<number>;
  _ggml_backend_reg_get(_0: bigint): Promise<bigint>;
  _ggml_backend_meta_device(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<bigint>;
  _ggml_fopen(_0: bigint, _1: bigint): Promise<bigint>;
  _llama_adapter_lora_init_from_file_ptr(_0: bigint, _1: bigint): Promise<bigint>;
  _gguf_type_name(_0: number): Promise<bigint>;
  _gguf_get_key(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_backend_buffer_name(_0: bigint): bigint;
  _llama_adapter_meta_count(_0: bigint): Promise<number>;
  _llama_adapter_meta_key_by_index(_0: bigint, _1: number, _2: bigint, _3: bigint): Promise<number>;
  _llama_adapter_meta_val_str_by_index(_0: bigint, _1: number, _2: bigint, _3: bigint): Promise<number>;
  _llama_adapter_get_alora_n_invocation_tokens(_0: bigint): Promise<bigint>;
  _llama_adapter_get_alora_invocation_tokens(_0: bigint): Promise<bigint>;
  _llama_batch_ext_add(_0: bigint, _1: number): Promise<number>;
  _llama_chat_builtin_templates(_0: bigint, _1: bigint): Promise<number>;
  _bicore_llama_set_context_progress_v1(_0: bigint): void;
  _ggml_backend_dev_host_buffer_type(_0: bigint): Promise<bigint>;
  _llama_set_abort_callback(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_backend_buffer_get_base(_0: bigint): Promise<bigint>;
  _ggml_backend_sched_synchronize(_0: bigint): Promise<void>;
  _ggml_backend_sched_get_n_copies(_0: bigint): Promise<number>;
  _ggml_backend_event_free(_0: bigint): Promise<void>;
  _ggml_opt_free(_0: bigint): Promise<void>;
  _ggml_op_desc(_0: bigint): bigint;
  _ggml_backend_sched_new_child(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: bigint, _5: number, _6: number): Promise<bigint>;
  _ggml_backend_sched_set_copy_callback(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_backend_tensor_get_async(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint): Promise<void>;
  _ggml_backend_tensor_set_async(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint): Promise<void>;
  _ggml_backend_sched_reserve_size(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_backend_sched_split_graph(_0: bigint, _1: bigint): Promise<void>;
  _ggml_backend_is_cpu(_0: bigint): Promise<number>;
  _ggml_backend_event_new(_0: bigint): Promise<bigint>;
  _ggml_backend_event_synchronize(_0: bigint): Promise<void>;
  _ggml_backend_sched_can_reuse(_0: bigint): Promise<number>;
  _ggml_backend_sched_graph_compute_async(_0: bigint, _1: bigint): Promise<number>;
  _ggml_backend_event_wait(_0: bigint, _1: bigint): Promise<void>;
  _ggml_backend_event_record(_0: bigint, _1: bigint): Promise<void>;
  _ggml_backend_tensor_set_n(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint): Promise<void>;
  _ggml_set_param(_0: bigint): Promise<void>;
  _ggml_graph_size(_0: bigint): Promise<number>;
  _ggml_opt_prepare_alloc(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint): Promise<void>;
  _ggml_opt_alloc(_0: bigint, _1: number): Promise<void>;
  _ggml_opt_labels(_0: bigint): Promise<bigint>;
  _ggml_set_zero(_0: bigint): Promise<bigint>;
  _ggml_opt_eval(_0: bigint, _1: bigint): Promise<void>;
  _ggml_opt_dataset_ndata(_0: bigint): Promise<bigint>;
  _ggml_opt_dataset_get_batch_host(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint): Promise<void>;
  _ggml_blck_size(_0: number): Promise<bigint>;
  _llama_init_from_model_with_allocation_status(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _llama_detach_threadpool(_0: bigint): Promise<void>;
  _llama_set_n_threads(_0: bigint, _1: number, _2: number): Promise<void>;
  _llama_set_embeddings(_0: bigint, _1: number): Promise<void>;
  _llama_get_logits(_0: bigint): Promise<bigint>;
  _llama_get_embeddings_seq(_0: bigint, _1: number): Promise<bigint>;
  _llama_get_sampled_candidates_count_ith(_0: bigint, _1: number): Promise<number>;
  _llama_memory_seq_keep(_0: bigint, _1: number): Promise<void>;
  _llama_memory_seq_div(_0: bigint, _1: number, _2: number, _3: number, _4: number): Promise<void>;
  _llama_memory_seq_pos_min(_0: bigint, _1: number): Promise<number>;
  _llama_state_get_size(_0: bigint): Promise<bigint>;
  _llama_state_get_data(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _llama_state_set_data(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _llama_state_load_file(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint): Promise<number>;
  _llama_state_seq_save_file(_0: bigint, _1: bigint, _2: number, _3: bigint, _4: bigint): Promise<bigint>;
  _llama_state_seq_load_file(_0: bigint, _1: bigint, _2: number, _3: bigint, _4: bigint, _5: bigint): Promise<bigint>;
  _llama_bicore_qwen4_prepare_rows_v1(_0: bigint, _1: bigint): Promise<number>;
  _llama_decode_bicore_with_sampler(_0: bigint, _1: bigint, _2: bigint): Promise<number>;
  _llama_decode_bicore_qwen4_pair(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<number>;
  _llama_finish_bicore_qwen4_pair(_0: bigint, _1: bigint, _2: number, _3: number): Promise<number>;
  _llama_finish_bicore_qwen4_pair_and_continue(_0: bigint, _1: bigint, _2: number, _3: bigint, _4: bigint): Promise<number>;
  _llama_decode_bicore_qwen4_window(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: bigint): Promise<number>;
  _llama_bicore_qwen4_window_capacity(_0: bigint, _1: bigint): number;
  _llama_finish_bicore_qwen4_window(_0: bigint, _1: bigint, _2: number, _3: number, _4: number): Promise<number>;
  _llama_perf_context_print(_0: bigint): Promise<void>;
  _llama_bicore_qwen4_ranked_window_capacity(_0: bigint, _1: bigint): number;
  _llama_decode_bicore_qwen4_ranked_window(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: bigint): Promise<number>;
  _llama_sample_bicore_qwen4_ranked_window(_0: bigint, _1: bigint, _2: bigint, _3: number): number;
  _llama_opt_param_filter_all(_0: bigint, _1: bigint): Promise<number>;
  _llama_opt_epoch(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: bigint): Promise<void>;
  _ggml_backend_tensor_copy_n(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_backend_buffer_get_usage(_0: bigint): Promise<number>;
  _llama_max_parallel_sequences(): Promise<bigint>;
  _ggml_mul_mat_ext(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint): Promise<bigint>;
  _ggml_ceil(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_mul_mat_id_ext(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint): Promise<bigint>;
  _ggml_group_norm(_0: bigint, _1: bigint, _2: number, _3: number): Promise<bigint>;
  _ggml_reglu_split(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_swiglu(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_swiglu_oai(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number): Promise<bigint>;
  _ggml_geglu(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_geglu_erf(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_reglu(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_argsort_top_k(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_add_id(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<bigint>;
  _ggml_flash_attn_ext_rows(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: number, _7: number, _8: number): Promise<bigint>;
  _ggml_flash_attn_ext_set_bias(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_flash_attn_ext_set_n_kv_max(_0: bigint, _1: number): Promise<void>;
  _ggml_needs_scale(_0: number): Promise<number>;
  _ggml_fill_inplace(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_get_no_alloc(_0: bigint): Promise<number>;
  _ggml_unary(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_log_get(_0: bigint, _1: bigint): Promise<void>;
  _ggml_log_set(_0: bigint, _1: bigint): Promise<void>;
  _gguf_get_arr_str(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _gguf_get_val_data(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_backend_cpu_buffer_from_ptr(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_quantize_chunk(_0: number, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: bigint): Promise<bigint>;
  _ggml_rope_ext_inplace(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: number, _5: number, _6: number, _7: number, _8: number, _9: number, _10: number, _11: number, _12: number): Promise<bigint>;
  _ggml_backend_alloc_ctx_tensors_from_buft_size(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_backend_dev_offload_op(_0: bigint, _1: bigint): Promise<number>;
  _ggml_custom_inplace(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: bigint, _5: number, _6: bigint): Promise<bigint>;
  _ggml_backend_tensor_alloc(_0: bigint, _1: bigint, _2: bigint): Promise<number>;
  _ggml_backend_tensor_copy_async(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<void>;
  _ggml_backend_graph_compute(_0: bigint, _1: bigint): Promise<number>;
  _llama_ftype_name(_0: number): Promise<bigint>;
  _gguf_get_val_u16(_0: bigint, _1: bigint): Promise<number>;
  _gguf_get_tensor_ne(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_validate_row_data(_0: number, _1: bigint, _2: bigint): Promise<number>;
  _gguf_set_val_i32(_0: bigint, _1: bigint, _2: number): Promise<void>;
  _gguf_set_val_u64(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _gguf_set_arr_str(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<void>;
  _gguf_set_arr_data(_0: bigint, _1: bigint, _2: number, _3: bigint, _4: bigint): Promise<void>;
  _gguf_write_to_file(_0: bigint, _1: bigint, _2: number): Promise<number>;
  _ggml_get_max_tensor_size(_0: bigint): Promise<bigint>;
  _ggml_backend_dev_buffer_from_host_ptr(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<bigint>;
  _ggml_backend_reg_dev_count(_0: bigint): Promise<bigint>;
  _ggml_backend_reg_dev_get(_0: bigint, _1: bigint): Promise<bigint>;
  _llama_model_get_bicore_memory_placement_v1(_0: bigint, _1: bigint): Promise<number>;
  _llama_model_get_bicore_memory_placement_v2(_0: bigint, _1: bigint): Promise<number>;
  _llama_model_n_embd_out(_0: bigint): Promise<number>;
  _llama_model_n_head(_0: bigint): Promise<number>;
  _llama_model_n_head_kv(_0: bigint): Promise<number>;
  _llama_model_n_cls_out(_0: bigint): Promise<number>;
  _llama_model_cls_label(_0: bigint, _1: number): Promise<bigint>;
  _llama_model_rope_freq_scale_train(_0: bigint): Promise<number>;
  _llama_model_meta_count(_0: bigint): Promise<number>;
  _llama_model_meta_key_by_index(_0: bigint, _1: number, _2: bigint, _3: bigint): Promise<number>;
  _llama_model_meta_val_str_by_index(_0: bigint, _1: number, _2: bigint, _3: bigint): Promise<number>;
  _llama_model_desc(_0: bigint, _1: bigint, _2: bigint): Promise<number>;
  _llama_model_ftype(_0: bigint): Promise<number>;
  _llama_model_size(_0: bigint): Promise<bigint>;
  _llama_model_n_params(_0: bigint): Promise<bigint>;
  _ggml_fp16_to_fp32_row(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_rwkv_wkv7(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: bigint, _7: bigint): Promise<bigint>;
  _ggml_xielu(_0: bigint, _1: bigint, _2: number, _3: number, _4: number, _5: number): Promise<bigint>;
  _ggml_set_1d(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<bigint>;
  _ggml_is_empty(_0: bigint): Promise<number>;
  _ggml_conv_1d_dw_ph(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number): Promise<bigint>;
  _llama_model_quantize(_0: bigint, _1: bigint, _2: bigint): Promise<number>;
  _gguf_set_kv(_0: bigint, _1: bigint): Promise<void>;
  _gguf_remove_key(_0: bigint, _1: bigint): Promise<bigint>;
  _gguf_set_val_u16(_0: bigint, _1: bigint, _2: number): Promise<void>;
  _gguf_set_tensor_type(_0: bigint, _1: bigint, _2: number): Promise<void>;
  _gguf_get_meta_size(_0: bigint): Promise<bigint>;
  _gguf_get_meta_data(_0: bigint, _1: bigint): Promise<void>;
  _llama_sampler_sample(_0: bigint, _1: bigint, _2: number): Promise<number>;
  _llama_sampler_chain_remove(_0: bigint, _1: number): Promise<bigint>;
  _llama_perf_sampler_print(_0: bigint): Promise<void>;
  _llama_perf_sampler_reset(_0: bigint): Promise<void>;
  _llama_vocab_get_score(_0: bigint, _1: number): Promise<number>;
  _llama_vocab_is_control(_0: bigint, _1: number): Promise<number>;
  _llama_vocab_eot(_0: bigint): Promise<number>;
  _llama_vocab_nl(_0: bigint): Promise<number>;
  _llama_vocab_pad(_0: bigint): Promise<number>;
  _llama_vocab_get_add_sep(_0: bigint): Promise<number>;
  _llama_vocab_fim_pre(_0: bigint): Promise<number>;
  _llama_vocab_fim_suf(_0: bigint): Promise<number>;
  _llama_vocab_fim_mid(_0: bigint): Promise<number>;
  _llama_vocab_fim_pad(_0: bigint): Promise<number>;
  _llama_vocab_fim_rep(_0: bigint): Promise<number>;
  _llama_vocab_fim_sep(_0: bigint): Promise<number>;
  _ggml_backend_register(_0: bigint): Promise<void>;
  _ggml_backend_device_register(_0: bigint): Promise<void>;
  _ggml_backend_dev_by_name(_0: bigint): Promise<bigint>;
  _ggml_backend_init_by_name(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_backend_init_best(): Promise<bigint>;
  _ggml_backend_load(_0: bigint): Promise<bigint>;
  _ggml_backend_unload(_0: bigint): Promise<void>;
  _ggml_backend_load_all_from_path(_0: bigint): Promise<void>;
  _ggml_backend_cpu_reg(): Promise<bigint>;
  _ggml_get_type_traits_cpu(_0: number): Promise<bigint>;
  _ggml_numa_init(_0: number): Promise<void>;
  _ggml_is_numa(): Promise<number>;
  _ggml_new_i32(_0: bigint, _1: number): Promise<bigint>;
  _ggml_set_i32(_0: bigint, _1: number): Promise<bigint>;
  _ggml_new_f32(_0: bigint, _1: number): Promise<bigint>;
  _ggml_set_f32(_0: bigint, _1: number): Promise<bigint>;
  _ggml_get_i32_1d(_0: bigint, _1: number): Promise<number>;
  _ggml_get_i32_nd(_0: bigint, _1: number, _2: number, _3: number, _4: number): Promise<number>;
  _ggml_set_i32_1d(_0: bigint, _1: number, _2: number): Promise<void>;
  _ggml_set_i32_nd(_0: bigint, _1: number, _2: number, _3: number, _4: number, _5: number): Promise<void>;
  _ggml_get_f32_1d(_0: bigint, _1: number): Promise<number>;
  _ggml_get_f32_nd(_0: bigint, _1: number, _2: number, _3: number, _4: number): Promise<number>;
  _ggml_set_f32_1d(_0: bigint, _1: number, _2: number): Promise<void>;
  _ggml_set_f32_nd(_0: bigint, _1: number, _2: number, _3: number, _4: number, _5: number): Promise<void>;
  _ggml_cpu_fp16_to_fp32(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_threadpool_free(_0: bigint): Promise<void>;
  _ggml_threadpool_pause(_0: bigint): Promise<void>;
  _ggml_threadpool_resume(_0: bigint): Promise<void>;
  _ggml_unravel_index(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint): Promise<void>;
  _ggml_get_unary_op(_0: bigint): Promise<number>;
  _ggml_get_glu_op(_0: bigint): Promise<number>;
  _ggml_threadpool_new(_0: bigint): Promise<bigint>;
  _ggml_graph_compute(_0: bigint, _1: bigint): Promise<number>;
  _ggml_cpu_init(): Promise<void>;
  _ggml_graph_compute_with_ctx(_0: bigint, _1: bigint, _2: number): Promise<number>;
  _ggml_new_buffer(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_cpu_fp32_to_fp32(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_cpu_fp32_to_fp16(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_cpu_fp32_to_bf16(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_cpu_fp32_to_i32(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_cpu_bf16_to_fp32(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_cpu_has_avx(): Promise<number>;
  _ggml_cpu_has_avx_vnni(): Promise<number>;
  _ggml_cpu_has_avx2(): Promise<number>;
  _ggml_cpu_has_avx512(): Promise<number>;
  _ggml_cpu_has_avx512_vbmi(): Promise<number>;
  _ggml_cpu_has_avx512_vnni(): Promise<number>;
  _ggml_cpu_has_avx512_bf16(): Promise<number>;
  _ggml_cpu_has_amx_int8(): Promise<number>;
  _ggml_cpu_has_bmi2(): Promise<number>;
  _ggml_cpu_has_fma(): Promise<number>;
  _ggml_cpu_has_arm_fma(): Promise<number>;
  _ggml_cpu_has_riscv_v(): Promise<number>;
  _ggml_cpu_get_rvv_vlen(): Promise<number>;
  _ggml_cpu_has_f16c(): Promise<number>;
  _ggml_cpu_has_fp16_va(): Promise<number>;
  _ggml_cpu_has_wasm_simd(): Promise<number>;
  _ggml_cpu_has_llamafile(): Promise<number>;
  _ggml_cpu_has_sse3(): Promise<number>;
  _ggml_cpu_has_ssse3(): Promise<number>;
  _ggml_cpu_has_vsx(): Promise<number>;
  _ggml_cpu_has_vxe(): Promise<number>;
  _ggml_cpu_has_neon(): Promise<number>;
  _ggml_cpu_has_dotprod(): Promise<number>;
  _ggml_cpu_has_sve(): Promise<number>;
  _ggml_cpu_has_matmul_int8(): Promise<number>;
  _ggml_cpu_get_sve_cnt(): Promise<number>;
  _ggml_cpu_has_sme(): Promise<number>;
  _ggml_cpu_has_sme2(): Promise<number>;
  _ggml_backend_cpu_init(): Promise<bigint>;
  _ggml_guid_matches(_0: bigint, _1: bigint): Promise<number>;
  _ggml_backend_cpu_set_n_threads(_0: bigint, _1: number): Promise<void>;
  _ggml_backend_cpu_set_threadpool(_0: bigint, _1: bigint): Promise<void>;
  _ggml_backend_cpu_set_abort_callback(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_backend_cpu_set_use_ref(_0: bigint, _1: number): Promise<void>;
  _ggml_can_repeat(_0: bigint, _1: bigint): Promise<number>;
  _ggml_is_contiguous_rows(_0: bigint): Promise<number>;
  _ggml_is_contiguous_1(_0: bigint): Promise<number>;
  _ggml_is_contiguous_channels(_0: bigint): Promise<number>;
  _ggml_prec_get_acc(_0: bigint): Promise<number>;
  _ggml_get_data_f32(_0: bigint): Promise<bigint>;
  _ggml_prec_get_src(_0: bigint, _1: number): Promise<number>;
  _ggml_backend_buffer_get_alloc_size(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_are_same_stride(_0: bigint, _1: bigint): Promise<number>;
  _ggml_unary_op_name(_0: number): Promise<bigint>;
  _ggml_is_contiguously_allocated(_0: bigint): Promise<number>;
  _ggml_set_abort_callback(_0: bigint): Promise<bigint>;
  _ggml_status_to_string(_0: number): Promise<bigint>;
  _ggml_fp32_to_bf16_row_ref(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_fp32_to_bf16_row(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_version(): Promise<bigint>;
  _ggml_commit(): Promise<bigint>;
  _ggml_cycles(): Promise<bigint>;
  _ggml_cycles_per_ms(): Promise<bigint>;
  _ggml_print_object(_0: bigint): Promise<void>;
  _ggml_print_objects(_0: bigint): Promise<void>;
  _ggml_nbytes_pad(_0: bigint): Promise<bigint>;
  _ggml_op_symbol(_0: number): Promise<bigint>;
  _ggml_glu_op_name(_0: number): Promise<bigint>;
  _ggml_is_3d(_0: bigint): Promise<number>;
  _ggml_ftype_to_ggml_type(_0: number): Promise<number>;
  _ggml_is_transposed(_0: bigint): Promise<number>;
  _ggml_is_contiguous_0(_0: bigint): Promise<number>;
  _ggml_is_contiguous_2(_0: bigint): Promise<number>;
  _ggml_is_contiguous_to_1(_0: bigint): Promise<number>;
  _ggml_is_contiguous_to_2(_0: bigint): Promise<number>;
  _ggml_is_contiguous_to_3(_0: bigint): Promise<number>;
  _ggml_is_permuted(_0: bigint): Promise<number>;
  _ggml_is_view(_0: bigint): Promise<number>;
  _ggml_used_mem(_0: bigint): Promise<bigint>;
  _ggml_set_no_alloc(_0: bigint, _1: number): Promise<void>;
  _ggml_get_mem_buffer(_0: bigint): Promise<bigint>;
  _ggml_get_data(_0: bigint): Promise<bigint>;
  _ggml_view_tensor(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_dup_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_add_inplace(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_add_cast(_0: bigint, _1: bigint, _2: bigint, _3: number): Promise<bigint>;
  _ggml_acc(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: bigint): Promise<bigint>;
  _ggml_acc_inplace(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: bigint): Promise<bigint>;
  _ggml_sub_inplace(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_mul_inplace(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_div_inplace(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_sqr_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_sqrt_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_log_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_expm1(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_expm1_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_unary_inplace(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_softplus_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_sin_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_cos_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_count_equal(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_repeat_back(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_abs_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_sgn_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_neg_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_step_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_tanh_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_elu_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_relu_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_sigmoid_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_gelu_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_gelu_erf_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_gelu_quick_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_silu_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_silu_back(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_sigmoid_back(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_exp_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_floor(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_floor_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_ceil_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_round_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_trunc(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_trunc_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_glu(_0: bigint, _1: bigint, _2: number, _3: number): Promise<bigint>;
  _ggml_glu_split(_0: bigint, _1: bigint, _2: bigint, _3: number): Promise<bigint>;
  _ggml_reglu_swapped(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_geglu_swapped(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_geglu_erf_swapped(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_geglu_quick(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_geglu_quick_swapped(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_norm_inplace(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_rms_norm_inplace(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_rms_norm_back(_0: bigint, _1: bigint, _2: bigint, _3: number): Promise<bigint>;
  _ggml_group_norm_inplace(_0: bigint, _1: bigint, _2: number, _3: number): Promise<bigint>;
  _ggml_l2_norm_inplace(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_scale_inplace(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_scale_bias_inplace(_0: bigint, _1: bigint, _2: number, _3: number): Promise<bigint>;
  _ggml_set(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: bigint): Promise<bigint>;
  _ggml_set_inplace(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: bigint): Promise<bigint>;
  _ggml_set_1d_inplace(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<bigint>;
  _ggml_set_2d(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint): Promise<bigint>;
  _ggml_set_2d_inplace(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint): Promise<bigint>;
  _ggml_reshape(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_get_rows_back(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<bigint>;
  _ggml_clamp_inplace(_0: bigint, _1: bigint, _2: number, _3: number): Promise<bigint>;
  _ggml_soft_max_inplace(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_soft_max_ext_inplace(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number): Promise<bigint>;
  _ggml_soft_max_ext_back(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number): Promise<bigint>;
  _ggml_soft_max_ext_back_inplace(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number): Promise<bigint>;
  _ggml_rope(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number): Promise<bigint>;
  _ggml_rope_multi_inplace(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: number, _5: bigint, _6: number, _7: number, _8: number, _9: number, _10: number, _11: number, _12: number, _13: number): Promise<bigint>;
  _ggml_rope_inplace(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number): Promise<bigint>;
  _ggml_rope_multi_back(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: number, _5: bigint, _6: number, _7: number, _8: number, _9: number, _10: number, _11: number, _12: number, _13: number): Promise<bigint>;
  _ggml_rope_set_truncate(_0: bigint, _1: number): Promise<bigint>;
  _ggml_im2col_back(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: number, _5: number, _6: number, _7: number, _8: number, _9: number, _10: number): Promise<bigint>;
  _ggml_im2col_3d(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: number, _5: number, _6: number, _7: number, _8: number, _9: number, _10: number, _11: number, _12: number, _13: number): Promise<bigint>;
  _ggml_conv_3d(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: number, _5: number, _6: number, _7: number, _8: number, _9: number, _10: number, _11: number, _12: number): Promise<bigint>;
  _ggml_conv_2d_sk_p0(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_conv_2d_s1_ph(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_conv_3d_direct(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number, _5: number, _6: number, _7: number, _8: number, _9: number, _10: number, _11: number, _12: number, _13: number, _14: number): Promise<bigint>;
  _ggml_conv_transpose_2d_p0(_0: bigint, _1: bigint, _2: bigint, _3: number): Promise<bigint>;
  _ggml_pool_2d_back(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number, _5: number, _6: number, _7: number, _8: number, _9: number): Promise<bigint>;
  _ggml_pad_circular(_0: bigint, _1: bigint, _2: number, _3: number, _4: number, _5: number): Promise<bigint>;
  _ggml_pad_ext_circular(_0: bigint, _1: bigint, _2: number, _3: number, _4: number, _5: number, _6: number, _7: number, _8: number, _9: number): Promise<bigint>;
  _ggml_timestep_embedding(_0: bigint, _1: bigint, _2: number, _3: number): Promise<bigint>;
  _ggml_flash_attn_ext_get_prec(_0: bigint): Promise<number>;
  _ggml_flash_attn_ext_add_sinks(_0: bigint, _1: bigint): Promise<void>;
  _ggml_flash_attn_ext_has_indexed_bias(_0: bigint): Promise<number>;
  _ggml_flash_attn_ext_add_indexed_bias(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_flash_attn_back(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: number): Promise<bigint>;
  _ggml_win_part(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_win_unpart(_0: bigint, _1: bigint, _2: number, _3: number, _4: number): Promise<bigint>;
  _ggml_get_rel_pos(_0: bigint, _1: bigint, _2: number, _3: number): Promise<bigint>;
  _ggml_add_rel_pos(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<bigint>;
  _ggml_add_rel_pos_inplace(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<bigint>;
  _ggml_map_custom1(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: bigint): Promise<bigint>;
  _ggml_map_custom1_inplace(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: bigint): Promise<bigint>;
  _ggml_map_custom2(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: number, _5: bigint): Promise<bigint>;
  _ggml_map_custom2_inplace(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: number, _5: bigint): Promise<bigint>;
  _ggml_map_custom3(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: number, _6: bigint): Promise<bigint>;
  _ggml_map_custom3_inplace(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: number, _6: bigint): Promise<bigint>;
  _ggml_sleep(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_cross_entropy_loss(_0: bigint, _1: bigint, _2: bigint): Promise<bigint>;
  _ggml_cross_entropy_loss_back(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<bigint>;
  _ggml_opt_step_adamw(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint): Promise<bigint>;
  _ggml_opt_step_sgd(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<bigint>;
  _ggml_solve_tri(_0: bigint, _1: bigint, _2: bigint, _3: number, _4: number, _5: number): Promise<bigint>;
  _ggml_build_backward_expand(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_graph_cpy(_0: bigint, _1: bigint): Promise<void>;
  _ggml_graph_dup(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_graph_reset(_0: bigint): Promise<void>;
  _ggml_graph_get_grad_acc(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_graph_clear(_0: bigint): Promise<void>;
  _ggml_graph_nodes(_0: bigint): Promise<bigint>;
  _ggml_graph_add_node(_0: bigint, _1: bigint): Promise<void>;
  _ggml_graph_get_grad(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_graph_print(_0: bigint): Promise<void>;
  _ggml_graph_dump_dot(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_set_loss(_0: bigint): Promise<void>;
  _ggml_quantize_init(_0: number): Promise<void>;
  _ggml_quantize_requires_imatrix(_0: number): Promise<number>;
  _ggml_backend_buffer_get_alignment(_0: bigint): Promise<bigint>;
  _ggml_gallocr_new_n(_0: bigint, _1: number): Promise<bigint>;
  _ggml_gallocr_new(_0: bigint): Promise<bigint>;
  _ggml_gallocr_new_child(_0: bigint): Promise<bigint>;
  _ggml_gallocr_can_reuse(_0: bigint): Promise<number>;
  _ggml_gallocr_free(_0: bigint): Promise<void>;
  _ggml_gallocr_reserve_n_size(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint): Promise<void>;
  _ggml_gallocr_reserve_n(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<number>;
  _ggml_gallocr_reserve(_0: bigint, _1: bigint): Promise<number>;
  _ggml_gallocr_alloc_graph(_0: bigint, _1: bigint): Promise<number>;
  _ggml_gallocr_get_buffer_size(_0: bigint, _1: number): Promise<bigint>;
  _ggml_backend_buft_alloc_buffer_n(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_backend_buft_get_alloc_size_n(_0: bigint, _1: bigint, _2: number): Promise<bigint>;
  _ggml_backend_buffer_init_tensor(_0: bigint, _1: bigint): Promise<number>;
  _ggml_backend_buffer_get_max_size(_0: bigint): Promise<bigint>;
  _ggml_backend_guid(_0: bigint): Promise<bigint>;
  _ggml_backend_alloc_buffer(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_backend_get_alignment(_0: bigint): Promise<bigint>;
  _ggml_backend_get_max_size(_0: bigint): Promise<bigint>;
  _ggml_backend_tensor_set_2d_async(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: bigint, _7: bigint): Promise<void>;
  _ggml_backend_tensor_get_2d_async(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: bigint, _7: bigint): Promise<void>;
  _ggml_backend_tensor_set_2d(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: bigint): Promise<void>;
  _ggml_backend_tensor_get_2d(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: bigint): Promise<void>;
  _ggml_backend_tensor_get_n(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint): Promise<void>;
  _ggml_backend_graph_plan_create(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_backend_graph_plan_free(_0: bigint, _1: bigint): Promise<void>;
  _ggml_backend_graph_plan_compute(_0: bigint, _1: bigint): Promise<number>;
  _ggml_backend_graph_compute_async(_0: bigint, _1: bigint): Promise<number>;
  _ggml_backend_offload_op(_0: bigint, _1: bigint): Promise<number>;
  _ggml_backend_compare_graph_backend(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: bigint): Promise<number>;
  _ggml_backend_meta_split_axis_name(_0: number): Promise<bigint>;
  _ggml_opt_dataset_free(_0: bigint): Promise<void>;
  _ggml_opt_dataset_shuffle(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_opt_dataset_get_batch(_0: bigint, _1: bigint, _2: bigint, _3: bigint): Promise<void>;
  _ggml_opt_reset(_0: bigint, _1: number): Promise<void>;
  _ggml_opt_static_graphs(_0: bigint): Promise<number>;
  _ggml_opt_inputs(_0: bigint): Promise<bigint>;
  _ggml_opt_outputs(_0: bigint): Promise<bigint>;
  _ggml_opt_loss(_0: bigint): Promise<bigint>;
  _ggml_opt_pred(_0: bigint): Promise<bigint>;
  _ggml_opt_ncorrect(_0: bigint): Promise<bigint>;
  _ggml_opt_grad_acc(_0: bigint, _1: bigint): Promise<bigint>;
  _ggml_opt_result_init(): Promise<bigint>;
  _ggml_opt_result_free(_0: bigint): Promise<void>;
  _ggml_opt_result_reset(_0: bigint): Promise<void>;
  _ggml_opt_result_ndata(_0: bigint, _1: bigint): Promise<void>;
  _ggml_opt_result_loss(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_opt_result_pred(_0: bigint, _1: bigint): Promise<void>;
  _ggml_opt_result_accuracy(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _ggml_opt_epoch(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: bigint): Promise<void>;
  _ggml_opt_epoch_callback_progress_bar(_0: number, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: bigint): Promise<void>;
  _ggml_opt_fit(_0: bigint, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: number, _6: number, _7: bigint, _8: bigint, _9: bigint, _10: number, _11: number): Promise<void>;
  _ggml_opt_context_optimizer_type(_0: bigint): Promise<number>;
  _ggml_opt_optimizer_name(_0: number): Promise<bigint>;
  _gguf_get_val_u8(_0: bigint, _1: bigint): Promise<number>;
  _gguf_get_val_i8(_0: bigint, _1: bigint): Promise<number>;
  _gguf_get_val_i16(_0: bigint, _1: bigint): Promise<number>;
  _gguf_get_val_u64(_0: bigint, _1: bigint): Promise<bigint>;
  _gguf_get_val_i64(_0: bigint, _1: bigint): Promise<bigint>;
  _gguf_get_val_f64(_0: bigint, _1: bigint): Promise<number>;
  _gguf_set_val_u8(_0: bigint, _1: bigint, _2: number): Promise<void>;
  _gguf_set_val_i8(_0: bigint, _1: bigint, _2: number): Promise<void>;
  _gguf_set_val_i16(_0: bigint, _1: bigint, _2: number): Promise<void>;
  _gguf_set_val_i64(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _gguf_set_val_f64(_0: bigint, _1: bigint, _2: number): Promise<void>;
  _gguf_set_tensor_data(_0: bigint, _1: bigint, _2: bigint): Promise<void>;
  _gguf_write_to_file_ptr(_0: bigint, _1: bigint, _2: number): Promise<number>;
}

type EmbindString = ArrayBuffer|Uint8Array|Uint8ClampedArray|Int8Array|string;
export interface ClassHandle {
  isAliasOf(other: ClassHandle): boolean;
  delete(): void;
  deleteLater(): this;
  isDeleted(): boolean;
  // @ts-ignore - If targeting lower than ESNext, this symbol might not exist.
  [Symbol.dispose](): void;
  clone(): this;
}
export interface common_chat_roleValue<T extends number> {
  value: T;
}
export type common_chat_role = common_chat_roleValue<0>|common_chat_roleValue<1>|common_chat_roleValue<2>|common_chat_roleValue<3>|common_chat_roleValue<4>;

export interface common_chat_tool_choiceValue<T extends number> {
  value: T;
}
export type common_chat_tool_choice = common_chat_tool_choiceValue<0>|common_chat_tool_choiceValue<1>|common_chat_tool_choiceValue<2>;

export interface common_chat_formatValue<T extends number> {
  value: T;
}
export type common_chat_format = common_chat_formatValue<0>|common_chat_formatValue<1>|common_chat_formatValue<2>|common_chat_formatValue<3>|common_chat_formatValue<4>|common_chat_formatValue<5>;

export interface common_chat_continuationValue<T extends number> {
  value: T;
}
export type common_chat_continuation = common_chat_continuationValue<0>|common_chat_continuationValue<1>|common_chat_continuationValue<2>|common_chat_continuationValue<3>;

export interface common_reasoning_formatValue<T extends number> {
  value: T;
}
export type common_reasoning_format = common_reasoning_formatValue<0>|common_reasoning_formatValue<1>|common_reasoning_formatValue<2>|common_reasoning_formatValue<3>;

export interface common_grammar_trigger_typeValue<T extends number> {
  value: T;
}
export type common_grammar_trigger_type = common_grammar_trigger_typeValue<0>|common_grammar_trigger_typeValue<1>|common_grammar_trigger_typeValue<2>|common_grammar_trigger_typeValue<3>;

export interface common_reasoning_budget_stateValue<T extends number> {
  value: T;
}
export type common_reasoning_budget_state = common_reasoning_budget_stateValue<0>|common_reasoning_budget_stateValue<1>|common_reasoning_budget_stateValue<2>|common_reasoning_budget_stateValue<3>|common_reasoning_budget_stateValue<4>;

export interface string_vector extends ClassHandle, Iterable<string> {
  push_back(_0: EmbindString): void;
  resize(_0: number, _1: EmbindString): void;
  size(): number;
  get(_0: number): string | undefined;
  set(_0: number, _1: EmbindString): boolean;
}

export interface llama_tokens extends ClassHandle, Iterable<number> {
  push_back(_0: number): void;
  resize(_0: number, _1: number): void;
  size(): number;
  get(_0: number): number | undefined;
  set(_0: number, _1: number): boolean;
}

export interface llama_token_sequences extends ClassHandle, Iterable<llama_tokens> {
  push_back(_0: llama_tokens): void;
  resize(_0: number, _1: llama_tokens): void;
  size(): number;
  get(_0: number): llama_tokens | undefined;
  set(_0: number, _1: llama_tokens): boolean;
}

export interface size_vector extends ClassHandle, Iterable<bigint> {
  push_back(_0: bigint): void;
  resize(_0: number, _1: bigint): void;
  size(): number;
  get(_0: number): bigint | undefined;
  set(_0: number, _1: bigint): boolean;
}

export interface common_chat_messages extends ClassHandle, Iterable<common_chat_msg> {
  size(): number;
  get(_0: number): common_chat_msg | undefined;
  push_back(_0: common_chat_msg): void;
  resize(_0: number, _1: common_chat_msg): void;
  set(_0: number, _1: common_chat_msg): boolean;
}

export interface common_chat_tools extends ClassHandle, Iterable<common_chat_tool> {
  size(): number;
  get(_0: number): common_chat_tool | undefined;
  push_back(_0: common_chat_tool): void;
  resize(_0: number, _1: common_chat_tool): void;
  set(_0: number, _1: common_chat_tool): boolean;
}

export interface common_chat_tool_calls extends ClassHandle, Iterable<common_chat_tool_call> {
  size(): number;
  get(_0: number): common_chat_tool_call | undefined;
  push_back(_0: common_chat_tool_call): void;
  resize(_0: number, _1: common_chat_tool_call): void;
  set(_0: number, _1: common_chat_tool_call): boolean;
}

export interface common_chat_content_parts extends ClassHandle, Iterable<common_chat_msg_content_part> {
  size(): number;
  get(_0: number): common_chat_msg_content_part | undefined;
  push_back(_0: common_chat_msg_content_part): void;
  resize(_0: number, _1: common_chat_msg_content_part): void;
  set(_0: number, _1: common_chat_msg_content_part): boolean;
}

export interface common_chat_prompt_parts extends ClassHandle, Iterable<common_chat_prompt_part> {
  size(): number;
  get(_0: number): common_chat_prompt_part | undefined;
  push_back(_0: common_chat_prompt_part): void;
  resize(_0: number, _1: common_chat_prompt_part): void;
  set(_0: number, _1: common_chat_prompt_part): boolean;
}

export interface common_chat_message_diffs extends ClassHandle, Iterable<common_chat_msg_diff> {
  size(): number;
  get(_0: number): common_chat_msg_diff | undefined;
  push_back(_0: common_chat_msg_diff): void;
  resize(_0: number, _1: common_chat_msg_diff): void;
  set(_0: number, _1: common_chat_msg_diff): boolean;
}

export interface common_grammar_triggers extends ClassHandle, Iterable<common_grammar_trigger> {
  size(): number;
  get(_0: number): common_grammar_trigger | undefined;
  push_back(_0: common_grammar_trigger): void;
  resize(_0: number, _1: common_grammar_trigger): void;
  set(_0: number, _1: common_grammar_trigger): boolean;
}

export interface common_chat_delimiter_vector extends ClassHandle, Iterable<common_chat_msg_delimiter> {
  size(): number;
  get(_0: number): common_chat_msg_delimiter | undefined;
  push_back(_0: common_chat_msg_delimiter): void;
  resize(_0: number, _1: common_chat_msg_delimiter): void;
  set(_0: number, _1: common_chat_msg_delimiter): boolean;
}

export interface common_chat_span_vector extends ClassHandle, Iterable<common_chat_msg_span> {
  size(): number;
  get(_0: number): common_chat_msg_span | undefined;
  push_back(_0: common_chat_msg_span): void;
  resize(_0: number, _1: common_chat_msg_span): void;
  set(_0: number, _1: common_chat_msg_span): boolean;
}

export interface string_map extends ClassHandle {
  size(): number;
  get(_0: EmbindString): string | undefined;
  set(_0: EmbindString, _1: EmbindString): void;
  keys(): string_vector;
}

export interface bool_map extends ClassHandle {
  size(): number;
  get(_0: EmbindString): boolean | undefined;
  set(_0: EmbindString, _1: boolean): void;
  keys(): string_vector;
}

export interface size_map extends ClassHandle {
  size(): number;
  get(_0: bigint): bigint | undefined;
  set(_0: bigint, _1: bigint): void;
  keys(): size_vector;
}

export interface common_json extends ClassHandle {
  dump(_0: number): string;
  is_discarded(): boolean;
  is_null(): boolean;
  is_object(): boolean;
  is_array(): boolean;
  size(): bigint;
}

export interface system_clock_duration extends ClassHandle {
  count(): bigint;
}

export interface system_clock_time_point extends ClassHandle {
  time_since_epoch(): system_clock_duration;
}

export interface common_chat_tool_call extends ClassHandle {
  get name(): string;
  set name(value: EmbindString);
  get arguments(): string;
  set arguments(value: EmbindString);
  get id(): string;
  set id(value: EmbindString);
}

export interface common_chat_msg_content_part extends ClassHandle {
  get type(): string;
  set type(value: EmbindString);
  get text(): string;
  set text(value: EmbindString);
  get name(): string;
  set name(value: EmbindString);
}

export interface common_chat_msg extends ClassHandle {
  get role(): string;
  set role(value: EmbindString);
  get content(): string;
  set content(value: EmbindString);
  content_parts: common_chat_content_parts;
  tool_calls: common_chat_tool_calls;
  get reasoning_content(): string;
  set reasoning_content(value: EmbindString);
  get tool_name(): string;
  set tool_name(value: EmbindString);
  get tool_call_id(): string;
  set tool_call_id(value: EmbindString);
  get extra_json(): string;
  set extra_json(value: EmbindString);
  to_json_oaicompat(_0: boolean): common_json;
  render_content(_0: EmbindString): string;
  empty(): boolean;
  contains_media(): boolean;
}

export interface common_chat_tool extends ClassHandle {
  get name(): string;
  set name(value: EmbindString);
  get description(): string;
  set description(value: EmbindString);
  get parameters(): string;
  set parameters(value: EmbindString);
  defer_loading: boolean;
}

export interface common_chat_msg_diff extends ClassHandle {
  get reasoning_content_delta(): string;
  set reasoning_content_delta(value: EmbindString);
  get content_delta(): string;
  set content_delta(value: EmbindString);
  tool_call_index: bigint;
  tool_call_delta: common_chat_tool_call;
}

export interface common_grammar_trigger extends ClassHandle {
  type: common_grammar_trigger_type;
  get value(): string;
  set value(value: EmbindString);
  token: number;
}

export interface common_chat_msg_span extends ClassHandle {
  role: common_chat_role;
  pos: bigint;
  len: bigint;
  valid(): boolean;
}

export interface common_chat_msg_spans extends ClassHandle {
  spans: common_chat_span_vector;
  add(_0: common_chat_role, _1: bigint, _2: bigint): void;
  is_user_start(_0: number): boolean;
  last_user_message_pos(): number;
  last_user_message_end(): number;
}

export interface common_chat_msg_delimiter extends ClassHandle {
  role: common_chat_role;
  get delimiter(): string;
  set delimiter(value: EmbindString);
  tokens: llama_tokens;
}

export interface common_chat_msg_delimiters extends ClassHandle {
  delimiters: common_chat_delimiter_vector;
  add(_0: common_chat_role, _1: EmbindString): void;
  tokenize(_0: bigint): void;
  split(_0: llama_tokens, _1: size_map): common_chat_msg_spans;
}

export interface common_chat_templates_inputs extends ClassHandle {
  messages: common_chat_messages;
  get grammar(): string;
  set grammar(value: EmbindString);
  get json_schema(): string;
  set json_schema(value: EmbindString);
  add_generation_prompt: boolean;
  continue_final_message: common_chat_continuation;
  use_jinja: boolean;
  tools: common_chat_tools;
  tool_choice: common_chat_tool_choice;
  prompt_hints: boolean;
  parallel_tool_calls: boolean;
  reasoning_format: common_reasoning_format;
  enable_thinking: boolean;
  now: system_clock_time_point;
  chat_template_kwargs: string_map;
  add_bos: boolean;
  add_eos: boolean;
  force_pure_content: boolean;
}

export interface common_chat_prompt_part extends ClassHandle {
  get text(): string;
  set text(value: EmbindString);
  is_input: boolean;
}

export interface common_chat_prompt extends ClassHandle {
  parts: common_chat_prompt_parts;
  str(): string;
  append(_0: EmbindString, _1: boolean): void;
  replace_last(_0: EmbindString, _1: EmbindString): void;
}

export interface common_chat_input extends ClassHandle {
  get text(): string;
  set text(value: EmbindString);
  tokens: llama_tokens;
  size(): bigint;
  empty(): boolean;
  append(_0: EmbindString, _1: number): void;
  append_input(_0: common_chat_input): void;
  prepend(_0: EmbindString): void;
  prepend_input(_0: common_chat_input): void;
  truncate(_0: bigint): void;
  substr(_0: bigint, _1: bigint): common_chat_input;
}

export interface common_chat_params extends ClassHandle {
  format: common_chat_format;
  prompt: common_chat_prompt;
  get grammar(): string;
  set grammar(value: EmbindString);
  grammar_lazy: boolean;
  get generation_prompt(): string;
  set generation_prompt(value: EmbindString);
  supports_thinking: boolean;
  get thinking_start_tag(): string;
  set thinking_start_tag(value: EmbindString);
  thinking_end_tags: string_vector;
  grammar_triggers: common_grammar_triggers;
  preserved_tokens: string_vector;
  additional_stops: string_vector;
  message_delimiters: common_chat_msg_delimiters;
  parser: common_peg_arena;
}

export interface common_chat_parser_params extends ClassHandle {
  format: common_chat_format;
  generation_prompt: common_chat_input;
  debug: boolean;
  parser: common_peg_arena;
}

export interface common_chat_prompt_preset extends ClassHandle {
  get system(): string;
  set system(value: EmbindString);
  get user(): string;
  set user(value: EmbindString);
  has_language: boolean;
  get assistant_prefix(): string;
  set assistant_prefix(value: EmbindString);
}

export interface common_peg_arena extends ClassHandle {
  empty(): boolean;
  size(): bigint;
}

export interface common_chat_session_params extends ClassHandle {
  echo: boolean;
  debug: boolean;
}

export interface common_chat_session extends ClassHandle {
  prompt(): common_chat_prompt;
  format(): common_chat_format;
  msg(): common_chat_msg;
  parser(): common_peg_arena;
  grammar(): string;
  generation_prompt(): string;
  thinking_start_tag(): string;
  thinking_end_tags(): string_vector;
  additional_stops(): string_vector;
  message_delimiters(): common_chat_msg_delimiters;
  has_template(): boolean;
  feed(_0: common_chat_input): common_chat_msg;
  finish(_0: common_chat_input): common_chat_msg;
}

export interface common_chat_templates extends ClassHandle {
  apply(_0: common_chat_templates_inputs): common_chat_params;
  source(_0: EmbindString): string;
  was_explicit(): boolean;
  get_caps(): common_json;
  support_enable_thinking(): boolean;
  format_single(_0: common_chat_messages, _1: common_chat_msg, _2: boolean, _3: boolean): string;
  format_example(_0: boolean, _1: string_map): string;
  get_asr_prompt(): common_chat_prompt_preset;
  get_asr_prompt_with_language(_0: EmbindString): common_chat_prompt_preset;
  get_tts_prompt(_0: EmbindString, _1: EmbindString, _2: EmbindString): string;
}

interface EmbindModule {
  common_chat_role: {COMMON_CHAT_ROLE_UNKNOWN: common_chat_roleValue<0>, COMMON_CHAT_ROLE_SYSTEM: common_chat_roleValue<1>, COMMON_CHAT_ROLE_ASSISTANT: common_chat_roleValue<2>, COMMON_CHAT_ROLE_USER: common_chat_roleValue<3>, COMMON_CHAT_ROLE_TOOL: common_chat_roleValue<4>};
  common_chat_tool_choice: {COMMON_CHAT_TOOL_CHOICE_AUTO: common_chat_tool_choiceValue<0>, COMMON_CHAT_TOOL_CHOICE_REQUIRED: common_chat_tool_choiceValue<1>, COMMON_CHAT_TOOL_CHOICE_NONE: common_chat_tool_choiceValue<2>};
  common_chat_format: {COMMON_CHAT_FORMAT_CONTENT_ONLY: common_chat_formatValue<0>, COMMON_CHAT_FORMAT_PEG_SIMPLE: common_chat_formatValue<1>, COMMON_CHAT_FORMAT_PEG_NATIVE: common_chat_formatValue<2>, COMMON_CHAT_FORMAT_PEG_GEMMA4: common_chat_formatValue<3>, COMMON_CHAT_FORMAT_PEG_MINIMAX_M3: common_chat_formatValue<4>, COMMON_CHAT_FORMAT_COUNT: common_chat_formatValue<5>};
  common_chat_continuation: {COMMON_CHAT_CONTINUATION_NONE: common_chat_continuationValue<0>, COMMON_CHAT_CONTINUATION_AUTO: common_chat_continuationValue<1>, COMMON_CHAT_CONTINUATION_REASONING: common_chat_continuationValue<2>, COMMON_CHAT_CONTINUATION_CONTENT: common_chat_continuationValue<3>};
  common_reasoning_format: {COMMON_REASONING_FORMAT_NONE: common_reasoning_formatValue<0>, COMMON_REASONING_FORMAT_AUTO: common_reasoning_formatValue<1>, COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY: common_reasoning_formatValue<2>, COMMON_REASONING_FORMAT_DEEPSEEK: common_reasoning_formatValue<3>};
  common_grammar_trigger_type: {COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN: common_grammar_trigger_typeValue<0>, COMMON_GRAMMAR_TRIGGER_TYPE_WORD: common_grammar_trigger_typeValue<1>, COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN: common_grammar_trigger_typeValue<2>, COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL: common_grammar_trigger_typeValue<3>};
  common_reasoning_budget_state: {REASONING_BUDGET_IDLE: common_reasoning_budget_stateValue<0>, REASONING_BUDGET_COUNTING: common_reasoning_budget_stateValue<1>, REASONING_BUDGET_FORCING: common_reasoning_budget_stateValue<2>, REASONING_BUDGET_WAITING_UTF8: common_reasoning_budget_stateValue<3>, REASONING_BUDGET_DONE: common_reasoning_budget_stateValue<4>};
  string_vector: {
    new(): string_vector;
  };
  llama_tokens: {
    new(): llama_tokens;
  };
  llama_token_sequences: {
    new(): llama_token_sequences;
  };
  size_vector: {
    new(): size_vector;
  };
  common_chat_messages: {
    new(): common_chat_messages;
  };
  common_chat_tools: {
    new(): common_chat_tools;
  };
  common_chat_tool_calls: {
    new(): common_chat_tool_calls;
  };
  common_chat_content_parts: {
    new(): common_chat_content_parts;
  };
  common_chat_prompt_parts: {
    new(): common_chat_prompt_parts;
  };
  common_chat_message_diffs: {
    new(): common_chat_message_diffs;
  };
  common_grammar_triggers: {
    new(): common_grammar_triggers;
  };
  common_chat_delimiter_vector: {
    new(): common_chat_delimiter_vector;
  };
  common_chat_span_vector: {
    new(): common_chat_span_vector;
  };
  string_map: {
    new(): string_map;
  };
  bool_map: {
    new(): bool_map;
  };
  size_map: {
    new(): size_map;
  };
  common_json: {
    new(): common_json;
    parse(_0: EmbindString): common_json;
    parse_no_throw(_0: EmbindString): common_json;
    array(): common_json;
    object(): common_json;
  };
  system_clock_duration: {
    new(): system_clock_duration;
    new(_0: bigint): system_clock_duration;
  };
  system_clock_time_point: {
    new(): system_clock_time_point;
    new(_0: system_clock_duration): system_clock_time_point;
  };
  system_clock_period_num(): bigint;
  system_clock_period_den(): bigint;
  system_clock_now(): system_clock_time_point;
  common_chat_tool_call: {
    new(): common_chat_tool_call;
  };
  common_chat_msg_content_part: {
    new(): common_chat_msg_content_part;
  };
  common_chat_msg: {
    new(): common_chat_msg;
  };
  common_chat_tool: {
    new(): common_chat_tool;
  };
  common_chat_msg_diff: {
    new(): common_chat_msg_diff;
    compute_diffs(_0: common_chat_msg, _1: common_chat_msg): common_chat_message_diffs;
  };
  common_chat_no_tool_call_index(): bigint;
  common_grammar_trigger: {
    new(): common_grammar_trigger;
  };
  common_chat_msg_span: {
    new(): common_chat_msg_span;
  };
  common_chat_msg_spans: {
    new(): common_chat_msg_spans;
  };
  common_chat_msg_delimiter: {
    new(): common_chat_msg_delimiter;
  };
  common_chat_msg_delimiters: {
    new(): common_chat_msg_delimiters;
  };
  common_chat_templates_inputs: {
    new(): common_chat_templates_inputs;
  };
  common_chat_prompt_part: {
    new(): common_chat_prompt_part;
  };
  common_chat_prompt: {
    new(): common_chat_prompt;
    new(_0: EmbindString): common_chat_prompt;
  };
  common_chat_input: {
    new(): common_chat_input;
    new(_0: EmbindString): common_chat_input;
  };
  common_chat_input_tokenize(_0: bigint, _1: EmbindString): common_chat_input;
  common_chat_params: {
    new(): common_chat_params;
  };
  common_chat_parser_params: {
    new(): common_chat_parser_params;
    new(_0: common_chat_params): common_chat_parser_params;
  };
  common_chat_prompt_preset: {
    new(): common_chat_prompt_preset;
  };
  common_peg_arena: {
    new(): common_peg_arena;
  };
  common_chat_session_params: {
    new(): common_chat_session_params;
  };
  common_chat_session: {
    new(): common_chat_session;
    new(_0: common_chat_templates, _1: bigint, _2: common_chat_templates_inputs, _3: common_chat_session_params): common_chat_session;
  };
  common_chat_templates: {
    new(_0: bigint, _1: EmbindString): common_chat_templates;
    new(_0: bigint, _1: EmbindString, _2: EmbindString, _3: EmbindString): common_chat_templates;
  };
  common_chat_verify_template(_0: EmbindString, _1: boolean): boolean;
  common_chat_parse(_0: common_chat_input, _1: boolean, _2: common_chat_parser_params): common_chat_msg;
  common_chat_peg_parse(_0: common_peg_arena, _1: common_chat_input, _2: boolean, _3: common_chat_parser_params): common_chat_msg;
  common_chat_msgs_parse_oaicompat(_0: common_json): common_chat_messages;
  common_chat_msgs_to_json_oaicompat(_0: common_chat_messages, _1: boolean): common_json;
  common_chat_tools_parse_oaicompat(_0: common_json): common_chat_tools;
  common_chat_tools_to_json_oaicompat(_0: common_chat_tools): common_json;
  common_chat_continuation_parse(_0: common_json): common_chat_continuation;
  common_chat_tool_choice_parse_oaicompat(_0: EmbindString): common_chat_tool_choice;
  common_chat_role_from_string(_0: EmbindString): common_chat_role;
  common_chat_role_to_string(_0: common_chat_role): string;
  common_chat_format_name(_0: common_chat_format): string;
  common_reasoning_format_name(_0: common_reasoning_format): string;
  common_reasoning_format_from_name(_0: EmbindString): common_reasoning_format;
  json_schema_to_grammar(_0: common_json, _1: boolean): string;
  common_reasoning_budget_init(_0: bigint, _1: llama_token_sequences, _2: llama_token_sequences, _3: llama_tokens, _4: number, _5: common_reasoning_budget_state): bigint;
  common_reasoning_budget_get_state(_0: bigint): common_reasoning_budget_state;
  common_reasoning_budget_get_end_match_copy(_0: bigint): llama_tokens;
  common_reasoning_budget_force(_0: bigint): boolean;
}

export type MainModule = WasmModule & typeof RuntimeExports & EmbindModule;
export default function MainModuleFactory (options?: unknown): Promise<MainModule>;

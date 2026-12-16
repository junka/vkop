# Optimize one SPIR-V module, for the VKOP_SPIRV_OPT archive pass.
#
# Invoked per module by the archive rule in CMakeLists.txt:
#   cmake -DSRC=<in.spv> -DDST=<out.spv> -DSPIRV_OPT=<spirv-opt> -P this.cmake
#
# Two reasons this is a script rather than a plain COMMAND line:
#
#  * The target environment has to come from the module's own header word.
#    spirv-opt refuses a module whose SPIR-V version is newer than the
#    environment implies ("Invalid SPIR-V binary version 1.6 for target
#    environment SPIR-V 1.3"), and the archive mixes 1.3 modules (the generic
#    compile loop and vkop_shader_variant) with 1.6 ones (the probed
#    coopmat2 / coopvec / float8 rules). Reading the version here keeps the
#    mapping in ONE place instead of a flag at each of the 32 compile sites.
#
#  * A module spirv-opt cannot read at all -- capability enums from extensions
#    newer than the installed spirv-tools, e.g. Float8EXT (4212),
#    BFloat16CooperativeMatrixKHR (5116) or the DecodeVector spv1.6 rules --
#    must not fail the build. It is copied through unoptimized. The cost is
#    that those routes keep their old code; the alternative is a build that
#    cannot enable the option at all.
#
# The exit status is always 0 unless the copy itself failed, so a broken
# optimization never turns into a broken archive.

if(NOT SRC OR NOT DST OR NOT SPIRV_OPT)
    message(FATAL_ERROR "spirv_opt_one.cmake needs -DSRC, -DDST and -DSPIRV_OPT")
endif()

file(READ "${SRC}" _magic OFFSET 0 LIMIT 4 HEX)
if(NOT _magic STREQUAL "03022307")
    message(FATAL_ERROR "${SRC} is not a SPIR-V module (magic ${_magic})")
endif()
# The version word is little-endian, so the major and minor bytes are read at
# their own offsets instead of converting the whole 32-bit word.
file(READ "${SRC}" _minor_hex OFFSET 5 LIMIT 1 HEX)
file(READ "${SRC}" _major_hex OFFSET 6 LIMIT 1 HEX)
math(EXPR _major "0x${_major_hex}")
math(EXPR _minor "0x${_minor_hex}")

set(_env "")
if(_major GREATER 1)
    set(_env "spv1.${_minor}")
elseif(_major EQUAL 1)
    if(_minor GREATER_EQUAL 6)
        set(_env "spv1.6")
    elseif(_minor EQUAL 5)
        set(_env "spv1.5")
    elseif(_minor EQUAL 4)
        set(_env "spv1.4")
    else()
        # 1.0-1.3: the Vulkan 1.1 environment is the first that accepts 1.3 and
        # every older module compiles under it just as well.
        set(_env "vulkan1.1")
    endif()
else()
    set(_env "vulkan1.1")
endif()

execute_process(
    COMMAND "${SPIRV_OPT}" -O "--target-env=${_env}" "${SRC}" -o "${DST}"
    RESULT_VARIABLE _rc
    OUTPUT_QUIET ERROR_QUIET)

if(NOT _rc EQUAL 0 OR NOT EXISTS "${DST}")
    # configure_file, not file(COPY_FILE): the latter needs CMake 3.21 and this
    # project still configures from 3.10.
    configure_file("${SRC}" "${DST}" COPYONLY)
    message(STATUS "spirv-opt declined ${SRC} (SPIR-V ${_major}.${_minor}); "
                   "packed unoptimized")
endif()

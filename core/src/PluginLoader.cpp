#include <gnuradio-4.0/Graph_yaml_importer.hpp>
#include <gnuradio-4.0/PluginLoader.hpp>

#include <gnuradio-4.0/algorithm/fileio/FileIo.hpp>

namespace gr {

namespace detail {
std::expected<std::string, ParseError> readUriToString(std::string_view uri) {
    gr::algorithm::fileio::ReaderConfig config;
    auto                                readerExp = gr::algorithm::fileio::readAsync(uri, config);
    if (!readerExp) {
        return std::unexpected(ParseError{.message = "Failed to read URI"});
    }
    auto bytesExp = readerExp->get();
    if (!bytesExp) {
        return std::unexpected(ParseError{.message = "Failed to read URI"});
    }
    return std::string(bytesExp->begin(), bytesExp->end());
}

#ifdef INTERNAL_ENABLE_BLOCK_PLUGINS
void keepLoadedUntilExit(SharedLibrary&& library) {
    static std::vector<SharedLibrary> plainLibraries;
    plainLibraries.push_back(std::move(library));
}
#endif
} // namespace detail

PluginLoader& globalPluginLoader() {
    auto pluginPaths = [] {
        std::vector<std::string> result;

        auto* envpath = ::getenv("GNURADIO4_PLUGIN_DIRECTORIES");
        if (envpath == nullptr) {
            // TODO choose proper paths when we get the system GR installation done
            result.emplace_back("core/test/plugins");

        } else {
            std::string_view paths(envpath);

            auto i = paths.cbegin();

            // TODO If we want to support Windows, this should be ; there
            auto isSeparator = [](char c) { return c == ':'; };

            while (i != paths.cend()) {
                i      = std::find_if_not(i, paths.cend(), isSeparator);
                auto j = std::find_if(i, paths.cend(), isSeparator);

                if (i != paths.cend()) {
                    result.emplace_back(std::string_view(i, j));
                }
                i = j;
            }
        }

        return result;
    };

    static PluginLoader instance(gr::globalBlockRegistry(), {pluginPaths()});
    return instance;
}

} // namespace gr
